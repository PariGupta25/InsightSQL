"""
Business Recommendation Generator Module.
Translates verified findings and business impact into pragmatic, actionable recommendations.
Strictly structures output as: FINDING → BUSINESS IMPACT → RECOMMENDED ACTION.
"""

import pandas as pd
from typing import Dict, Any, Optional
from app.utils.helpers import call_gemini_llm, parse_json_safely, format_currency

RECOMMENDER_SYSTEM_PROMPT = """You are a Principal Business Strategist advising executive leadership.
Transform the verified analytical findings into a concrete, actionable business recommendation.

CRITICAL RULES:
1. Follow the strict structure:
   - "finding": Summary of what was empirically observed in the data.
   - "business_impact": The financial or operational risk/opportunity (e.g., revenue leakage, lifetime value loss).
   - "recommended_action": Practical, high-leverage business interventions (e.g., A/B tests, bundling, targeted incentives).
   - "assumptions_and_caveats": Clearly state that this is a strategic recommendation/hypothesis to be validated through testing, not an absolute certainty.
2. Clearly label recommendations as recommendations, never as proven facts.
3. Return ONLY valid JSON:
{
  "finding": "...",
  "business_impact": "...",
  "recommended_action": "...",
  "assumptions_and_caveats": "..."
}
"""

class BusinessRecommender:
    """Generates structured business recommendations based on validated analytical findings."""

    @classmethod
    def generate_recommendation(
        cls,
        question: str,
        plan: Dict[str, Any],
        insight: Dict[str, str],
        result_df: pd.DataFrame
    ) -> Dict[str, str]:
        """
        Synthesizes structured strategic recommendation.
        Tries Gemini LLM, falling back to data-backed deterministic recommendation.
        """
        # Try LLM first
        rec = cls._generate_with_llm(question, plan, insight, result_df)
        if rec and all(k in rec for k in ["finding", "business_impact", "recommended_action"]):
            return rec

        # Deterministic fallback
        return cls._deterministic_recommendation(question, plan, insight, result_df)

    @classmethod
    def _generate_with_llm(
        cls,
        question: str,
        plan: Dict[str, Any],
        insight: Dict[str, str],
        result_df: pd.DataFrame
    ) -> Optional[Dict[str, str]]:
        """Prompts Gemini with validated findings to generate strategic guidance."""
        table_str = result_df.to_string(index=False)
        user_prompt = f"""
Business Question: "{question}"
Analytical Objective: {plan.get('objective')}

Observed Finding:
{insight.get('finding')}

Interpretation:
{insight.get('interpretation')}

Verified Data Table:
{table_str}

Generate the structured JSON recommendation:
"""
        response_text = call_gemini_llm(
            prompt=user_prompt,
            system_instruction=RECOMMENDER_SYSTEM_PROMPT,
            json_mode=True
        )
        if not response_text:
            return None

        return parse_json_safely(response_text)

    @classmethod
    def _deterministic_recommendation(
        cls,
        question: str,
        plan: Dict[str, Any],
        insight: Dict[str, str],
        result_df: pd.DataFrame
    ) -> Dict[str, str]:
        """
        Generates domain-specific business recommendations based on the analyzed dimension.
        """
        q_lower = question.lower()
        dim_col = result_df.columns[0]
        finding_text = insight.get("finding", "Observed significant variance in customer churn across cohorts.")

        # Check for revenue column
        rev_col = next((c for c in result_df.columns if "revenue" in c.lower() or "risk" in c.lower()), None)
        total_risk = f" ({format_currency(result_df[rev_col].sum())} total monthly revenue at risk across segments)" if rev_col and pd.notna(result_df[rev_col].sum()) else ""

        # Case 1: Contract Analysis
        if "contract" in q_lower or "contract" in dim_col.lower():
            return {
                "finding": finding_text,
                "business_impact": (
                    f"Month-to-month contracts represent the highest attrition velocity{total_risk}. "
                    "Unsecured short-term subscribers cycle off the platform before their customer acquisition cost (CAC) "
                    "is fully recouped, depressing overall Customer Lifetime Value (LTV)."
                ),
                "recommended_action": (
                    "1. Pilot a 'Contract Transition Incentive' offering a 10-15% discount on months 1-3 for subscribers upgrading to an annual agreement.\n"
                    "2. Implement automated retention touchpoints at day 45 and day 75 for month-to-month subscribers with high usage.\n"
                    "3. Bundle complementary value services (e.g. streaming or cloud backup) conditioned on a 12-month commitment."
                ),
                "assumptions_and_caveats": (
                    "Recommendation based on observed historical correlation. "
                    "Financial viability depends on unit acquisition economics; run an A/B test on 10% of month-to-month subscribers before full rollout."
                )
            }

        # Case 2: Tenure Cohort Analysis
        if "tenure" in q_lower or "tenure" in dim_col.lower():
            return {
                "finding": finding_text,
                "business_impact": (
                    "Customer attrition is acutely concentrated in the first 0-12 months of tenure. "
                    "Losing subscribers early in their lifecycle severely damages cohort retention curves and compounds customer acquisition costs."
                ),
                "recommended_action": (
                    "1. Revamp the customer onboarding journey with proactive check-ins at day 7, 30, and 60.\n"
                    "2. Provide complimentary premium technical assistance or onboarding configuration for new customers.\n"
                    "3. Establish an early-warning telemetry system to detect accounts with low initial product engagement."
                ),
                "assumptions_and_caveats": (
                    "Assumes that early churn stems from onboarding friction and value realization lag. "
                    "Recommend pairing telemetry metrics with customer exit surveys to validate specific root causes."
                )
            }

        # Case 3: Revenue Risk
        if "revenue" in q_lower or "risk" in q_lower or rev_col:
            return {
                "finding": finding_text,
                "business_impact": (
                    f"The identified high-churn tiers account for substantial monthly recurring revenue leakage{total_risk}. "
                    "Losing higher-ARPU subscribers accelerates top-line revenue deterioration disproportionately."
                ),
                "recommended_action": (
                    "1. Deploy a VIP customer success escalation program for accounts with MonthlyCharges in the upper quartile.\n"
                    "2. Introduce flexible tiered rate plans or loyalty fee waivers before customers initiate contract termination.\n"
                    "3. Conduct targeted value audits on high-billing accounts showing decreased activity."
                ),
                "assumptions_and_caveats": (
                    "Requires monitoring the trade-off between concession discounts and prevented revenue attrition."
                )
            }

        # Generic Recommendation
        return {
            "finding": finding_text,
            "business_impact": (
                "Disparities in segment performance reveal addressable retention opportunities that can directly increase net recurring revenue."
            ),
            "recommended_action": (
                "1. Design targeted retention experiments customized to the highest-risk segment.\n"
                "2. A/B test pricing, contract terms, or service support incentives against a matched control group.\n"
                "3. Monitor segment churn velocity over 90 days to evaluate intervention efficacy."
            ),
            "assumptions_and_caveats": (
                "These recommendations represent data-backed business hypotheses that must be validated through controlled field experiments."
            )
        }
