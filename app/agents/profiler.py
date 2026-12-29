"""
Data Profiler Module.
Automatically inspects the dataset schema, data quality, data types,
missing values, cardinalities, and detects key target columns (e.g., Churn).
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

class DataProfiler:
    """Profiles a pandas DataFrame for data quality, schema, and analytical metadata."""

    @staticmethod
    def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans common edge cases in telecom datasets:
        e.g., handles whitespace in numerical columns like 'TotalCharges'
        without mutating the original DataFrame in unexpected ways.
        """
        df_clean = df.copy()
        
        # Check for TotalCharges or similar columns that might be string/object due to spaces
        for col in df_clean.columns:
            if not pd.api.types.is_numeric_dtype(df_clean[col]) and "charge" in col.lower():
                # Test if numeric when whitespace is stripped
                sample = df_clean[col].astype(str).str.strip()
                converted = pd.to_numeric(sample, errors="coerce")
                # If majority are converted to numeric, convert the column
                if converted.notna().sum() > len(df_clean) * 0.7:
                    df_clean[col] = converted
                    
        return df_clean

    @classmethod
    def profile_dataframe(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Performs comprehensive data profiling on the input DataFrame.
        """
        df = cls.clean_dataset(df)
        total_rows = len(df)
        total_cols = len(df.columns)
        
        if total_rows == 0:
            return {
                "total_rows": 0,
                "total_columns": total_cols,
                "duplicate_rows": 0,
                "missing_cells": 0,
                "missing_cells_pct": 0.0,
                "columns_summary": {},
                "numerical_columns": [],
                "categorical_columns": [],
                "statistics": {},
                "target_info": None,
                "schema_summary": "Empty dataset."
            }

        duplicate_rows = int(df.duplicated().sum())
        total_cells = total_rows * total_cols
        missing_cells = int(df.isna().sum().sum())
        missing_cells_pct = round((missing_cells / total_cells) * 100, 2) if total_cells > 0 else 0.0

        numerical_cols: List[str] = []
        categorical_cols: List[str] = []
        columns_summary: Dict[str, Any] = {}
        
        for col in df.columns:
            series = df[col]
            dtype = str(series.dtype)
            null_count = int(series.isna().sum())
            null_pct = round((null_count / total_rows) * 100, 2)
            n_unique = int(series.nunique(dropna=True))
            
            is_numeric = bool(pd.api.types.is_numeric_dtype(series))
            # Treat columns with low unique counts as categorical even if integer (e.g. SeniorCitizen)
            if is_numeric and n_unique > 10 and not col.lower().startswith("is_"):
                numerical_cols.append(col)
                cat_flag = False
            else:
                categorical_cols.append(col)
                cat_flag = True
                
            unique_samples = series.dropna().unique()
            sample_values = [str(x) for x in unique_samples[:8]]
            
            columns_summary[col] = {
                "name": col,
                "dtype": dtype,
                "null_count": null_count,
                "null_pct": null_pct,
                "unique_count": n_unique,
                "is_numeric": is_numeric,
                "is_categorical": cat_flag,
                "sample_values": sample_values
            }

        # Numeric statistics
        stats: Dict[str, Dict[str, float]] = {}
        for col in numerical_cols:
            s = df[col].dropna()
            if len(s) > 0:
                stats[col] = {
                    "mean": round(float(s.mean()), 2),
                    "median": round(float(s.median()), 2),
                    "min": round(float(s.min()), 2),
                    "max": round(float(s.max()), 2),
                    "std": round(float(s.std()), 2) if len(s) > 1 else 0.0
                }

        # Identify target Churn column
        target_info = cls._detect_churn_column(df, categorical_cols)

        # Build clean string schema for LLM
        schema_summary = cls._format_schema_for_llm(
            total_rows, total_cols, columns_summary, target_info
        )

        return {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "duplicate_rows": duplicate_rows,
            "missing_cells": missing_cells,
            "missing_cells_pct": missing_cells_pct,
            "columns_summary": columns_summary,
            "numerical_columns": numerical_cols,
            "categorical_columns": categorical_cols,
            "statistics": stats,
            "target_info": target_info,
            "schema_summary": schema_summary
        }

    @staticmethod
    def _detect_churn_column(df: pd.DataFrame, categorical_cols: List[str]) -> Optional[Dict[str, Any]]:
        """Finds target churn column and its positive indicator."""
        churn_candidates = ["churn", "churned", "churn_status", "attrition", "is_churn", "churn_flag"]
        
        target_col = None
        for col in df.columns:
            if col.lower() in churn_candidates:
                target_col = col
                break
                
        if not target_col:
            # Check substrings
            for col in df.columns:
                if any(c in col.lower() for c in churn_candidates):
                    target_col = col
                    break
                    
        if not target_col:
            return None

        series = df[target_col].dropna()
        unique_vals = list(series.unique())
        
        # Determine positive value
        positive_val = None
        for val in unique_vals:
            str_val = str(val).strip().lower()
            if str_val in ["yes", "1", "true", "churned", "churn"]:
                positive_val = val
                break
                
        if positive_val is None and unique_vals:
            positive_val = unique_vals[0]
            
        # Calculate baseline rate
        churn_count = int((series == positive_val).sum())
        total_count = len(series)
        churn_rate = round((churn_count / total_count) * 100, 2) if total_count > 0 else 0.0

        return {
            "column_name": target_col,
            "unique_values": [str(x) for x in unique_vals],
            "positive_value": str(positive_val),
            "churn_count": churn_count,
            "total_count": total_count,
            "baseline_churn_rate_pct": churn_rate
        }

    @staticmethod
    def _format_schema_for_llm(
        total_rows: int,
        total_cols: int,
        columns_summary: Dict[str, Any],
        target_info: Optional[Dict[str, Any]]
    ) -> str:
        """Formats the dataset profile into an LLM-friendly prompt context."""
        lines = [
            f"Table Name: churn_data",
            f"Row Count: {total_rows:,} rows, {total_cols} columns",
        ]
        
        if target_info:
            lines.append(
                f"Target Churn Column: '{target_info['column_name']}' "
                f"(Positive churn value = '{target_info['positive_value']}', "
                f"Baseline Churn Rate = {target_info['baseline_churn_rate_pct']}%)"
            )
        lines.append("\nColumns & Data:")

        for col, meta in columns_summary.items():
            sample_str = ", ".join(meta["sample_values"][:6])
            null_info = f", {meta['null_pct']}% null" if meta['null_pct'] > 0 else ""
            lines.append(
                f"- `{col}` ({meta['dtype']}{null_info}): {meta['unique_count']} unique values. Samples: [{sample_str}]"
            )
            
        return "\n".join(lines)
