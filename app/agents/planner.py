"""
Analysis Planner Module.
Translates plain-English business questions into a rigorous, structured analytical plan
based on the dataset schema and profile.
"""

from typing import Dict, Any, List, Optional
from app.utils.helpers import call_gemini_llm, parse_json_safely

PLANNER_SYSTEM_PROMPT = """You are an expert Senior Data & Business Analyst.
Given a user's business question about customer churn, a dataset schema, and profile summary,
you must produce a structured analytical plan.

DO NOT answer the question directly. You must plan the analysis to answer it rigorously.
Return ONLY valid JSON matching this schema:
{
  "business_question": "Exact original question",
  "objective": "Clear, precise business analytical objective",
  "relevant_columns": ["col1", "col2"],
  "metrics": ["metric1", "metric2"],
  "analysis_steps": ["Step 1...", "Step 2..."],
  "required_groupings": ["grouping_col1"],
  "recommended_visualization": {
    "type": "bar | grouped_bar | line | histogram | box | donut",
    "x_axis": "column_name",
    "y_axis": "column_name",
    "color": "column_name or null",
    "title": "Business chart title"
  },
  "assumptions": [
    "Assumption 1...",
    "Assumption 2..."
  ]
}

Guidelines:
- ONLY use columns that exist in the provided schema.
- For customer counts, use COUNT(*).
- For churn counts, count where Churn indicator is positive.
- For churn rate, calculate (churned / total * 100).
- If analyzing revenue risk, include MonthlyCharges or TotalCharges.
- Keep the plan focused and actionable.
"""

class AnalysisPlanner:
    """Plans data analysis for business questions."""

    @classmethod
    def generate_plan(cls, question: str, profile: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generates structured analytical plan.
        Tries Gemini LLM first, falling back to deterministic planning if unavailable.
        """
        # Try LLM if configured
        plan = cls._plan_with_llm(question, profile)
        if plan and cls._validate_plan_schema(plan):
            return plan

        # Deterministic fallback planner
        return cls._deterministic_plan(question, profile)

    @classmethod
    def _plan_with_llm(cls, question: str, profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Invokes Gemini LLM to create analytical plan."""
        schema_summary = profile.get("schema_summary", "")
        target_info = profile.get("target_info") or {}
        target_col = target_info.get("column_name", "Churn")
        pos_val = target_info.get("positive_value", "Yes")

        user_prompt = f"""
Dataset Profile & Schema:
{schema_summary}

Target Churn Column: '{target_col}' (Positive churn indicator = '{pos_val}')

User Business Question:
"{question}"

Generate the structured JSON analysis plan:
"""
        response_text = call_gemini_llm(
            prompt=user_prompt,
            system_instruction=PLANNER_SYSTEM_PROMPT,
            json_mode=True
        )
        if not response_text:
            return None

        parsed = parse_json_safely(response_text)
        return parsed

    @staticmethod
    def _validate_plan_schema(plan: Dict[str, Any]) -> bool:
        """Verifies that plan dictionary contains all required fields."""
        required_keys = [
            "business_question",
            "objective",
            "relevant_columns",
            "metrics",
            "analysis_steps",
            "required_groupings",
            "recommended_visualization",
            "assumptions"
        ]
        return all(key in plan for key in required_keys)

    @classmethod
    def _deterministic_plan(cls, question: str, profile: Dict[str, Any]) -> Dict[str, Any]:
        """
        Intelligent heuristic planner that constructs robust, data-backed plans
        even when offline or when no LLM API key is present.
        """
        q_lower = question.lower()
        cols = list(profile.get("columns_summary", {}).keys())
        target_info = profile.get("target_info") or {}
        churn_col = target_info.get("column_name", "Churn")
        pos_val = target_info.get("positive_value", "Yes")

        # Find available columns case-insensitively
        def find_col(name: str) -> Optional[str]:
            for c in cols:
                if c.lower() == name.lower():
                    return c
            return None

        contract_col = find_col("Contract") or "Contract"
        tenure_col = find_col("tenure") or "tenure"
        monthly_col = find_col("MonthlyCharges") or "MonthlyCharges"
        total_charges_col = find_col("TotalCharges") or "TotalCharges"
        tech_support_col = find_col("TechSupport") or "TechSupport"
        internet_col = find_col("InternetService") or "InternetService"
        payment_col = find_col("PaymentMethod") or "PaymentMethod"

        # Scenario 1: Contract Analysis ("Which contract type has the highest churn?", etc.)
        if "contract" in q_lower:
            return {
                "business_question": question,
                "objective": "Identify customer churn rates and volume across contract commitments to evaluate contract-level risk.",
                "relevant_columns": [contract_col, churn_col, monthly_col],
                "metrics": ["customer_count", "churn_count", "churn_rate_pct", "monthly_revenue_at_risk"],
                "analysis_steps": [
                    f"Aggregate records by `{contract_col}`.",
                    f"Calculate total customers and churned customers where `{churn_col}` = '{pos_val}'.",
                    "Compute churn percentage per contract type.",
                    f"Sum `{monthly_col}` for churned customers to evaluate monthly revenue loss per contract."
                ],
                "required_groupings": [contract_col],
                "recommended_visualization": {
                    "type": "bar",
                    "x_axis": contract_col,
                    "y_axis": "churn_rate_pct",
                    "color": None,
                    "title": "Churn Rate by Contract Type (%)"
                },
                "assumptions": [
                    f"`{churn_col}` = '{pos_val}' marks customer attrition.",
                    "Higher churn rates indicate higher vulnerability to competitor switching."
                ]
            }

        # Scenario 2: Tenure Analysis ("Does tenure affect churn?", "Tenure cohorts", etc.)
        if "tenure" in q_lower or "how long" in q_lower or "loyalty" in q_lower:
            return {
                "business_question": question,
                "objective": "Examine customer attrition across tenure cohorts to detect when customers are most likely to churn.",
                "relevant_columns": [tenure_col, churn_col, monthly_col],
                "metrics": ["customer_count", "churn_count", "churn_rate_pct"],
                "analysis_steps": [
                    f"Segment `{tenure_col}` into discrete cohorts (0-12 mos, 13-24 mos, 25-48 mos, 49-72 mos).",
                    "Aggregate customer counts and churned volumes per cohort.",
                    "Calculate cohort churn rates to identify early lifecycle attrition trends."
                ],
                "required_groupings": ["tenure_cohort"],
                "recommended_visualization": {
                    "type": "bar",
                    "x_axis": "tenure_cohort",
                    "y_axis": "churn_rate_pct",
                    "color": None,
                    "title": "Customer Churn Rate by Tenure Cohort"
                },
                "assumptions": [
                    f"`{tenure_col}` measures subscriber duration in months.",
                    f"`{churn_col}` = '{pos_val}' marks churned accounts."
                ]
            }

        # Scenario 3: Revenue Risk Analysis ("Which segment represents highest revenue risk?", etc.)
        if "revenue" in q_lower or "risk" in q_lower or "loss" in q_lower or "financial" in q_lower:
            return {
                "business_question": question,
                "objective": "Identify customer segments accounting for the greatest monthly recurring revenue loss due to churn.",
                "relevant_columns": [contract_col, internet_col, monthly_col, churn_col],
                "metrics": ["total_customers", "churn_count", "churn_rate_pct", "total_monthly_revenue", "monthly_revenue_at_risk"],
                "analysis_steps": [
                    f"Group customers by `{contract_col}` and `{internet_col}`.",
                    f"Count total subscribers and churned subscribers.",
                    f"Sum total `{monthly_col}` and `{monthly_col}` lost to churn (`{churn_col}` = '{pos_val}').",
                    "Rank segments by descending monthly revenue at risk."
                ],
                "required_groupings": [contract_col, internet_col],
                "recommended_visualization": {
                    "type": "grouped_bar",
                    "x_axis": contract_col,
                    "y_axis": "monthly_revenue_at_risk",
                    "color": internet_col,
                    "title": "Monthly Revenue Lost to Churn by Contract & Internet Service ($)"
                },
                "assumptions": [
                    f"`{monthly_col}` accurately reflects monthly recurring revenue (MRR) per subscriber.",
                    "Revenue risk equals the monthly billing lost from churned subscribers."
                ]
            }

        # Scenario 4: Retention Prioritization ("Which customer segment should we prioritize for retention?")
        if "prioritize" in q_lower or "retention" in q_lower or "priority" in q_lower or "segment" in q_lower:
            return {
                "business_question": question,
                "objective": "Identify the high-volume, high-churn customer segments where retention interventions yield the largest business impact.",
                "relevant_columns": [contract_col, tech_support_col, churn_col, monthly_col],
                "metrics": ["customer_count", "churn_count", "churn_rate_pct", "monthly_revenue_at_risk"],
                "analysis_steps": [
                    f"Group customers by `{contract_col}` and `{tech_support_col}`.",
                    f"Calculate churn volume and churn rate for each cross-segment.",
                    f"Compute monthly revenue at risk for each segment.",
                    "Order segments by churn volume and revenue impact to pinpoint retention priority."
                ],
                "required_groupings": [contract_col, tech_support_col],
                "recommended_visualization": {
                    "type": "grouped_bar",
                    "x_axis": contract_col,
                    "y_axis": "churn_rate_pct",
                    "color": tech_support_col,
                    "title": "Churn Rate Across Contract & Tech Support Segments (%)"
                },
                "assumptions": [
                    "High churn rate combined with high customer volume indicates top retention priority.",
                    "Support services like TechSupport can act as strong retention levers."
                ]
            }

        # Scenario 5: Payment Method / Billing
        if "payment" in q_lower or "billing" in q_lower or "paperless" in q_lower:
            return {
                "business_question": question,
                "objective": "Analyze churn disparities across payment and billing methods.",
                "relevant_columns": [payment_col, churn_col, monthly_col],
                "metrics": ["customer_count", "churn_count", "churn_rate_pct", "monthly_revenue_at_risk"],
                "analysis_steps": [
                    f"Group records by `{payment_col}`.",
                    f"Count total and churned customers where `{churn_col}` = '{pos_val}'.",
                    "Calculate churn rate and monthly billing exposure per payment method."
                ],
                "required_groupings": [payment_col],
                "recommended_visualization": {
                    "type": "bar",
                    "x_axis": payment_col,
                    "y_axis": "churn_rate_pct",
                    "color": None,
                    "title": "Churn Rate by Payment Method (%)"
                },
                "assumptions": [
                    "Friction in payment processing or manual invoicing may contribute to customer churn."
                ]
            }

        # Scenario 6: Tech Support / Services ("Why are customers churning?", "Does tech support prevent churn?")
        if "tech support" in q_lower or "support" in q_lower or "service" in q_lower or "security" in q_lower:
            service_col = tech_support_col if "support" in q_lower else internet_col
            return {
                "business_question": question,
                "objective": f"Evaluate the impact of service feature `{service_col}` on customer churn rates.",
                "relevant_columns": [service_col, churn_col, monthly_col],
                "metrics": ["customer_count", "churn_count", "churn_rate_pct"],
                "analysis_steps": [
                    f"Group records by `{service_col}`.",
                    f"Calculate churn volume and churn rate for subscribers with and without the service.",
                    "Compare churn rates across service adoption tiers."
                ],
                "required_groupings": [service_col],
                "recommended_visualization": {
                    "type": "bar",
                    "x_axis": service_col,
                    "y_axis": "churn_rate_pct",
                    "color": None,
                    "title": f"Churn Rate by {service_col} Adoption (%)"
                },
                "assumptions": [
                    "Adoption of value-add support services correlates with product stickiness."
                ]
            }

        # Default General Churn Question ("Why are customers churning?", or any unclassified question)
        return {
            "business_question": question,
            "objective": "Analyze the primary operational segment (Contract type) to understand core drivers of customer churn.",
            "relevant_columns": [contract_col, churn_col, monthly_col],
            "metrics": ["customer_count", "churn_count", "churn_rate_pct", "monthly_revenue_at_risk"],
            "analysis_steps": [
                f"Group customers by `{contract_col}`.",
                f"Compute customer volume, churn count (`{churn_col}` = '{pos_val}'), and churn rate percentage.",
                f"Calculate monthly revenue at risk (`{monthly_col}`).",
                "Rank segments to highlight key churn drivers."
            ],
            "required_groupings": [contract_col],
            "recommended_visualization": {
                "type": "bar",
                "x_axis": contract_col,
                "y_axis": "churn_rate_pct",
                "color": None,
                "title": "Customer Churn Rate by Contract Commitment (%)"
            },
            "assumptions": [
                f"`{churn_col}` = '{pos_val}' signifies churned accounts.",
                "Contract structure represents the primary churn commitment barrier."
            ]
        }
