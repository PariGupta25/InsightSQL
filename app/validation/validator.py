"""
Result Validator Module.
Performs rigorous business and data sanity checks on execution results:
- Percentage bounds ([0, 100]%)
- Non-negative counts
- Logical bounds (churn count <= total customers)
- Denominator non-zero / absence of infinity
- Independent metric recalculation
- Source dataset reconciliation
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

class ResultValidator:
    """Validates analytical execution results for factual reliability and correctness."""

    @classmethod
    def validate(
        cls,
        result_df: Optional[pd.DataFrame],
        plan: Dict[str, Any],
        source_df: pd.DataFrame,
        profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Executes comprehensive validation suite on the query results.
        Returns a structured validation dictionary.
        """
        issues: List[str] = []
        warnings: List[str] = []
        checks_performed: List[Dict[str, str]] = []

        # Check 1: Non-empty result
        if result_df is None or result_df.empty:
            issues.append("Query execution returned an empty result set (0 rows).")
            checks_performed.append({
                "name": "Non-Empty Result Check",
                "status": "FAIL",
                "details": "DataFrame is null or contains 0 rows."
            })
            return {
                "status": "FAIL",
                "issues": issues,
                "warnings": warnings,
                "checks_performed": checks_performed
            }

        checks_performed.append({
            "name": "Non-Empty Result Check",
            "status": "PASS",
            "details": f"Returned {len(result_df)} row(s) and {len(result_df.columns)} column(s)."
        })

        # Check 2: Missing or Infinite Values in output
        has_inf = np.isinf(result_df.select_dtypes(include=np.number)).any().any()
        if has_inf:
            issues.append("Result contains infinite values (division by zero).")
            checks_performed.append({
                "name": "Division by Zero / Infinity Check",
                "status": "FAIL",
                "details": "Infinite values detected in numerical calculations."
            })
        else:
            checks_performed.append({
                "name": "Division by Zero / Infinity Check",
                "status": "PASS",
                "details": "No infinite values detected."
            })

        # Check 3: Percentage bounds ([0, 100]%)
        pct_cols = [c for c in result_df.columns if any(k in c.lower() for k in ["pct", "rate", "percent", "%"])]
        pct_pass = True
        for col in pct_cols:
            series = pd.to_numeric(result_df[col], errors="coerce").dropna()
            if len(series) > 0:
                min_val, max_val = float(series.min()), float(series.max())
                if min_val < 0.0 or max_val > 100.0:
                    issues.append(f"Percentage column '{col}' has values outside [0, 100]: [{min_val:.2f}, {max_val:.2f}].")
                    pct_pass = False

        if pct_cols:
            checks_performed.append({
                "name": "Percentage Range Check",
                "status": "PASS" if pct_pass else "FAIL",
                "details": f"Checked {len(pct_cols)} percentage column(s): all values strictly between 0% and 100%." if pct_pass else "Out-of-range percentage values detected."
            })

        # Check 4: Non-negative Counts
        count_cols = [c for c in result_df.columns if any(k in c.lower() for k in ["count", "total_customers", "customer_count", "churn_count", "volume"])]
        count_pass = True
        for col in count_cols:
            series = pd.to_numeric(result_df[col], errors="coerce").dropna()
            if len(series) > 0 and series.min() < 0:
                issues.append(f"Count column '{col}' contains negative numbers (min={series.min()}).")
                count_pass = False

        if count_cols:
            checks_performed.append({
                "name": "Non-Negative Counts Check",
                "status": "PASS" if count_pass else "FAIL",
                "details": f"Checked {len(count_cols)} count column(s): no negative counts." if count_pass else "Negative counts found."
            })

        # Check 5: Logical Consistency (churn_count <= customer_count)
        churn_count_col = next((c for c in result_df.columns if "churn" in c.lower() and "count" in c.lower()), None)
        cust_count_col = next((c for c in result_df.columns if ("customer" in c.lower() or "total" in c.lower()) and "count" in c.lower()), None)

        if churn_count_col and cust_count_col:
            churn_series = pd.to_numeric(result_df[churn_count_col], errors="coerce").fillna(0)
            total_series = pd.to_numeric(result_df[cust_count_col], errors="coerce").fillna(0)
            violations = result_df[churn_series > total_series]
            if len(violations) > 0:
                issues.append(f"Logical inconsistency: '{churn_count_col}' exceeds '{cust_count_col}' in {len(violations)} row(s).")
                checks_performed.append({
                    "name": "Logical Churn Volume Bound",
                    "status": "FAIL",
                    "details": f"Violations where churn count exceeds total customers in {len(violations)} rows."
                })
            else:
                checks_performed.append({
                    "name": "Logical Churn Volume Bound",
                    "status": "PASS",
                    "details": "Verified: Churned customers do not exceed total customer count for any segment."
                })

        # Check 6: Independent Recalculation Check
        rate_col = next((c for c in result_df.columns if "churn" in c.lower() and ("rate" in c.lower() or "pct" in c.lower())), None)
        if churn_count_col and cust_count_col and rate_col:
            recalc_pass = True
            for idx, row in result_df.iterrows():
                tot = float(row[cust_count_col])
                chn = float(row[churn_count_col])
                reported = float(row[rate_col])
                if tot > 0:
                    expected = round((chn / tot) * 100.0, 2)
                    if abs(reported - expected) > 0.2: # allow small rounding difference
                        issues.append(f"Recalculation mismatch at row {idx}: reported {reported}%, recalculated {expected}%.")
                        recalc_pass = False
                        break
            checks_performed.append({
                "name": "Independent Metric Recalculation",
                "status": "PASS" if recalc_pass else "FAIL",
                "details": "All reported rates independently verified against raw numerator and denominator." if recalc_pass else "Rate discrepancy detected."
            })

        # Check 7: Source Dataset Reconciliation
        if cust_count_col:
            result_total_cust = int(pd.to_numeric(result_df[cust_count_col], errors="coerce").sum())
            source_total_rows = len(source_df)
            
            # Check if groupings partition full dataset (no filter in plan)
            if result_total_cust == source_total_rows:
                checks_performed.append({
                    "name": "Source Reconciliation Check",
                    "status": "PASS",
                    "details": f"Segment customer counts sum precisely to full dataset ({result_total_cust:,} customers)."
                })
            elif abs(result_total_cust - source_total_rows) <= source_total_rows * 0.05:
                warnings.append(f"Total customers in analysis ({result_total_cust:,}) differs slightly from source ({source_total_rows:,}), likely due to null exclusions or filters.")
                checks_performed.append({
                    "name": "Source Reconciliation Check",
                    "status": "PASS",
                    "details": f"Segment total ({result_total_cust:,}) is within 5% of source population ({source_total_rows:,})."
                })
            else:
                warnings.append(f"Segment sum ({result_total_cust:,}) differs from total source rows ({source_total_rows:,}). Verify if filter was applied.")
                checks_performed.append({
                    "name": "Source Reconciliation Check",
                    "status": "WARN",
                    "details": f"Analyzed {result_total_cust:,} of {source_total_rows:,} source records."
                })

        # Final Status determination
        if issues:
            status = "FAIL"
        elif warnings:
            status = "WARN"
        else:
            status = "PASS"

        return {
            "status": status,
            "issues": issues,
            "warnings": warnings,
            "checks_performed": checks_performed
        }
