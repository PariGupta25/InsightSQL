"""
Insight Generator Module.
Produces rigorous, data-backed insights strictly grounded in validated results.
Enforces separation between objective empirical findings and non-causal business interpretations.
"""

import pandas as pd
from typing import Dict, Any, Optional
from app.utils.helpers import call_gemini_llm, parse_json_safely, format_currency, format_percentage

INSIGHT_SYSTEM_PROMPT = """You are a Senior Business Analyst presenting executive insights.
Given the verified data table, analysis plan, and validation report, produce a concise insight.

CRITICAL RULES:
1. Finding: State ONLY what the verified data empirically shows. Include exact numbers, percentages, and segment names from the table. Never fabricate or extrapolate.
2. Interpretation: Explain the business context and behavioral dynamics. NEVER assert unproven causal claims (e.g., do NOT say "month-to-month contracts cause churn"; say "customers on month-to-month contracts exhibit substantially higher observed churn rates").
3. Return ONLY valid JSON:
{
  "finding": "Factual description of the numbers...",
  "interpretation": "Contextual business interpretation..."
}
"""

class InsightGenerator:
    """Generates structured findings and interpretations from validated analysis."""

    @classmethod
    def generate_insight(
        cls,
        question: str,
        plan: Dict[str, Any],
        result_df: pd.DataFrame,
        validation_report: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        Creates insight with strict separation of Finding vs Interpretation.
        Uses Gemini LLM if available, otherwise generates exact deterministic insight.
        """
        if result_df is None or result_df.empty:
            return {
                "finding": "No records matched the analytical criteria.",
                "interpretation": "Insufficient data available to draw statistical inferences."
            }

        # Try LLM first
        insight = cls._generate_with_llm(question, plan, result_df, validation_report)
        if insight and "finding" in insight and "interpretation" in insight:
            return insight

        # Deterministic fallback grounded directly in the dataframe
        return cls._deterministic_insight(question, plan, result_df)

    @classmethod
    def _generate_with_llm(
        cls,
        question: str,
        plan: Dict[str, Any],
        result_df: pd.DataFrame,
        validation_report: Dict[str, Any]
    ) -> Optional[Dict[str, str]]:
        """Prompts Gemini with validated data to create findings."""
        table_str = result_df.to_string(index=False)
        user_prompt = f"""
Business Question: "{question}"
Analytical Objective: {plan.get('objective')}
Validation Status: {validation_report.get('status')}

Verified Analysis Result Table:
{table_str}

Produce the structured JSON with 'finding' and 'interpretation':
"""
        response_text = call_gemini_llm(
            prompt=user_prompt,
            system_instruction=INSIGHT_SYSTEM_PROMPT,
            json_mode=True
        )
        if not response_text:
            return None

        return parse_json_safely(response_text)

    @classmethod
    def _deterministic_insight(
        cls,
        question: str,
        plan: Dict[str, Any],
        result_df: pd.DataFrame
    ) -> Dict[str, str]:
        """
        Synthesizes an exact, factual insight from the result DataFrame.
        """
        # Find dimension column (first non-numeric)
        dim_col = result_df.columns[0]
        for col in result_df.columns:
            if not pd.api.types.is_numeric_dtype(result_df[col]):
                dim_col = col
                break

        # Find rate and count columns
        rate_col = next((c for c in result_df.columns if "rate" in c.lower() or "pct" in c.lower()), None)
        churn_count_col = next((c for c in result_df.columns if "churn" in c.lower() and "count" in c.lower()), None)
        rev_col = next((c for c in result_df.columns if "revenue" in c.lower() or "risk" in c.lower()), None)

        if rate_col and len(result_df) >= 1:
            sorted_by_rate = result_df.sort_values(by=rate_col, ascending=False)
            highest_row = sorted_by_rate.iloc[0]
            lowest_row = sorted_by_rate.iloc[-1]

            high_name = str(highest_row[dim_col])
            high_rate = float(highest_row[rate_col])
            
            low_name = str(lowest_row[dim_col])
            low_rate = float(lowest_row[rate_col])

            high_count_str = f" ({int(highest_row[churn_count_col]):,} churned customers)" if churn_count_col else ""
            rev_str = f" with {format_currency(highest_row[rev_col])} in monthly revenue at risk" if rev_col and pd.notna(highest_row[rev_col]) else ""

            if len(result_df) > 1:
                ratio = round(high_rate / low_rate, 1) if low_rate > 0 else "significantly"
                ratio_text = f" ({ratio}x higher than {low_name} at {format_percentage(low_rate)})" if low_rate > 0 else ""
                
                finding = (
                    f"Across evaluated {dim_col.replace('_', ' ').lower()} segments, **{high_name}** exhibits the highest observed churn rate "
                    f"at **{format_percentage(high_rate)}**{high_count_str}{ratio_text}{rev_str}. "
                    f"In contrast, **{low_name}** records the lowest churn at **{format_percentage(low_rate)}**."
                )
            else:
                finding = (
                    f"The analyzed segment **{high_name}** demonstrates an observed churn rate of **{format_percentage(high_rate)}**{high_count_str}{rev_str}."
                )

            # Construct contextual non-causal interpretation
            interpretation = (
                f"Subscribers in the '{high_name}' cohort display a markedly higher propensity to terminate service. "
                f"While the data demonstrates a strong statistical correlation between {dim_col.replace('_', ' ').lower()} "
                f"and customer churn, this reflects operational commitment barriers and switching friction rather than proving "
                f"direct product dissatisfaction as a sole causal driver."
            )
            return {"finding": finding, "interpretation": interpretation}

        # Generic fallback
        finding = f"Analysis of {len(result_df)} segment(s) successfully executed. The leading segment '{result_df.iloc[0, 0]}' represents {result_df.iloc[0, 1]} in the primary analytical metric."
        interpretation = "Variance across segments indicates distinct behavioral cohorts that warrant tailored operational engagement."
        return {"finding": finding, "interpretation": interpretation}
