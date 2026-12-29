"""
Code Generator Module.
Generates DuckDB SQL and/or Python code strictly adhering to the dataset schema
and analysis plan. Supports iterative self-correction when execution errors occur.
"""

import re
from typing import Dict, Any, List, Optional
from app.utils.helpers import call_gemini_llm

SQL_GEN_SYSTEM_PROMPT = """You are an expert SQL Engineer specializing in DuckDB analytics.
You generate SQL queries to execute on an in-memory DuckDB table named `churn_data`.

Rules:
1. ONLY query the table `churn_data`.
2. ONLY select or reference columns that explicitly exist in the provided schema. NEVER hallucinate columns.
3. Churn Rate Calculation:
   ROUND(COUNT(CASE WHEN {churn_col} = '{positive_val}' THEN 1 END) * 100.0 / NULLIF(COUNT(*), 0), 2) AS churn_rate_pct
4. Customer Volume: COUNT(*) AS customer_count (or total_customers)
5. Churn Volume: COUNT(CASE WHEN {churn_col} = '{positive_val}' THEN 1 END) AS churn_count
6. Monthly Revenue at Risk:
   ROUND(SUM(CASE WHEN {churn_col} = '{positive_val}' THEN {monthly_charges_col} ELSE 0 END), 2) AS monthly_revenue_at_risk
7. Ensure all denominators use NULLIF(..., 0) to prevent division by zero.
8. Group by all non-aggregated select columns.
9. Return ONLY pure SQL. Do not include explanation or markdown formatting other than ```sql ... ```.
"""

class CodeGenerator:
    """Generates executable DuckDB SQL from an analytical plan and schema profile."""

    @classmethod
    def generate_sql(
        cls,
        plan: Dict[str, Any],
        profile: Dict[str, Any],
        error_history: Optional[List[str]] = None
    ) -> str:
        """
        Generates SQL string based on analysis plan and dataset profile.
        If error_history is supplied, prompts LLM to fix the previous error.
        Falls back to robust deterministic SQL generation if LLM is unavailable.
        """
        # Attempt LLM generation
        sql = cls._generate_with_llm(plan, profile, error_history)
        if sql:
            return cls._clean_sql_string(sql)

        # Fallback to deterministic generation
        return cls._deterministic_sql(plan, profile)

    @classmethod
    def _generate_with_llm(
        cls,
        plan: Dict[str, Any],
        profile: Dict[str, Any],
        error_history: Optional[List[str]] = None
    ) -> Optional[str]:
        """Prompts Gemini to generate DuckDB SQL."""
        target_info = profile.get("target_info") or {}
        churn_col = target_info.get("column_name", "Churn")
        pos_val = target_info.get("positive_value", "Yes")
        
        # Identify monthly charges column if available
        monthly_col = "MonthlyCharges"
        for col in profile.get("columns_summary", {}).keys():
            if "month" in col.lower() and "charge" in col.lower():
                monthly_col = col
                break

        system_instruction = SQL_GEN_SYSTEM_PROMPT.format(
            churn_col=churn_col,
            positive_val=pos_val,
            monthly_charges_col=monthly_col
        )

        schema_summary = profile.get("schema_summary", "")

        user_prompt = f"""
Dataset Schema:
{schema_summary}

Analysis Plan:
- Question: {plan.get('business_question')}
- Objective: {plan.get('objective')}
- Relevant Columns: {plan.get('relevant_columns')}
- Metrics: {plan.get('metrics')}
- Required Groupings: {plan.get('required_groupings')}
- Analysis Steps: {plan.get('analysis_steps')}
"""
        if error_history:
            user_prompt += f"\nPREVIOUS ATTEMPT FAILED WITH ERROR:\n"
            for err in error_history:
                user_prompt += f"- {err}\n"
            user_prompt += "\nPlease fix the query so it executes cleanly in DuckDB without errors.\n"

        user_prompt += "\nGenerate the DuckDB SQL query:"

        return call_gemini_llm(prompt=user_prompt, system_instruction=system_instruction, temperature=0.1)

    @staticmethod
    def _clean_sql_string(sql_text: str) -> str:
        """Extracts SQL query from markdown fences or trims whitespace."""
        sql_text = sql_text.strip()
        match = re.search(r"```(?:sql)?\s*([\s\S]*?)\s*```", sql_text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return sql_text

    @classmethod
    def _deterministic_sql(cls, plan: Dict[str, Any], profile: Dict[str, Any]) -> str:
        """
        Synthesizes accurate DuckDB SQL based on structured plan and schema.
        Guarantees zero syntax errors and handles special cohort groupings.
        """
        cols = list(profile.get("columns_summary", {}).keys())
        target_info = profile.get("target_info") or {}
        churn_col = target_info.get("column_name", "Churn")
        pos_val = target_info.get("positive_value", "Yes")

        def find_col(name: str) -> Optional[str]:
            for c in cols:
                if c.lower() == name.lower():
                    return c
            return None

        tenure_col = find_col("tenure") or "tenure"
        monthly_col = find_col("MonthlyCharges")
        has_monthly = monthly_col is not None

        groupings = plan.get("required_groupings", [])

        # Case 1: Tenure cohort binning
        if any("tenure" in g.lower() for g in groupings) and tenure_col in cols:
            rev_metric = f",\n    ROUND(SUM(CASE WHEN \"{churn_col}\" = '{pos_val}' THEN \"{monthly_col}\" ELSE 0 END), 2) AS monthly_revenue_at_risk" if has_monthly else ""
            return f"""SELECT 
    CASE 
        WHEN "{tenure_col}" <= 12 THEN '0-12 Months'
        WHEN "{tenure_col}" <= 24 THEN '13-24 Months'
        WHEN "{tenure_col}" <= 48 THEN '25-48 Months'
        ELSE '49-72 Months'
    END AS tenure_cohort,
    COUNT(*) AS customer_count,
    COUNT(CASE WHEN "{churn_col}" = '{pos_val}' THEN 1 END) AS churn_count,
    ROUND(COUNT(CASE WHEN "{churn_col}" = '{pos_val}' THEN 1 END) * 100.0 / NULLIF(COUNT(*), 0), 2) AS churn_rate_pct{rev_metric}
FROM churn_data
GROUP BY 1
ORDER BY MIN("{tenure_col}") ASC;"""

        # Case 2: Grouped columns (1 or more)
        valid_groupings = [g for g in groupings if g in cols]
        if not valid_groupings:
            # Fallback to first categorical column or contract
            for c in cols:
                if c != churn_col and profile.get("columns_summary", {}).get(c, {}).get("is_categorical"):
                    valid_groupings.append(c)
                    break
        if not valid_groupings:
            valid_groupings = [cols[0]]

        select_groups = ", ".join([f'"{g}"' for g in valid_groupings])
        group_by = ", ".join([f'"{g}"' for g in valid_groupings])
        
        rev_fields = ""
        if has_monthly:
            rev_fields = f""",
    ROUND(SUM(\"{monthly_col}\"), 2) AS total_monthly_revenue,
    ROUND(SUM(CASE WHEN \"{churn_col}\" = '{pos_val}' THEN \"{monthly_col}\" ELSE 0 END), 2) AS monthly_revenue_at_risk"""

        # Choose order by
        order_clause = "ORDER BY churn_rate_pct DESC"
        if "revenue" in plan.get("objective", "").lower() and has_monthly:
            order_clause = "ORDER BY monthly_revenue_at_risk DESC"

        return f"""SELECT 
    {select_groups},
    COUNT(*) AS customer_count,
    COUNT(CASE WHEN "{churn_col}" = '{pos_val}' THEN 1 END) AS churn_count,
    ROUND(COUNT(CASE WHEN "{churn_col}" = '{pos_val}' THEN 1 END) * 100.0 / NULLIF(COUNT(*), 0), 2) AS churn_rate_pct{rev_fields}
FROM churn_data
GROUP BY {group_by}
{order_clause};"""
