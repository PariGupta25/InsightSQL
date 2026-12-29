"""
End-to-End Pipeline Tests for AI Business Analyst.
Verifies the complete 8-stage pipeline across multiple business questions:
Question -> Plan -> Code -> Execute -> Validate -> Chart -> Insight -> Recommendation
"""

import pytest
import pandas as pd
from pathlib import Path
from app.agents.profiler import DataProfiler
from app.agents.planner import AnalysisPlanner
from app.execution.executor import ExecutionEngine
from app.validation.validator import ResultValidator
from app.visualization.charts import ChartGenerator
from app.agents.insight_generator import InsightGenerator
from app.agents.recommender import BusinessRecommender

@pytest.fixture(scope="module")
def telco_df():
    data_path = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"
    assert data_path.exists(), "telco_churn.csv must exist"
    df = pd.read_csv(data_path)
    return DataProfiler.clean_dataset(df)

@pytest.fixture(scope="module")
def profile(telco_df):
    return DataProfiler.profile_dataframe(telco_df)

@pytest.mark.parametrize("question", [
    "Which contract type has the highest churn?",
    "Does tenure affect churn?",
    "Which segment represents the highest revenue risk?",
    "Which customer segment should we prioritize for retention?"
])
def test_full_pipeline_end_to_end(question, telco_df, profile):
    # Stage 1: Planning
    plan = AnalysisPlanner.generate_plan(question, profile)
    assert plan is not None
    assert "objective" in plan
    assert "relevant_columns" in plan
    assert len(plan["relevant_columns"]) > 0
    assert "required_groupings" in plan

    # Stage 2 & 3: Code Generation & Execution
    exec_result = ExecutionEngine.execute_with_retry(plan, profile, telco_df, max_retries=3)
    assert exec_result["status"] == "SUCCESS", f"Execution failed: {exec_result.get('error_history')}"
    result_df = exec_result["result_df"]
    assert result_df is not None
    assert len(result_df) > 0, "Execution returned zero rows"

    # Stage 4: Result Validation
    validation_report = ResultValidator.validate(result_df, plan, telco_df, profile)
    assert validation_report["status"] in ["PASS", "WARN"], f"Validation failed with issues: {validation_report['issues']}"
    assert len(validation_report["issues"]) == 0

    # Stage 5: Chart Generation
    fig = ChartGenerator.create_chart(result_df, plan)
    assert fig is not None, "Plotly figure should be generated"

    # Stage 6: Insight Generation
    insight = InsightGenerator.generate_insight(question, plan, result_df, validation_report)
    assert "finding" in insight and insight["finding"]
    assert "interpretation" in insight and insight["interpretation"]

    # Stage 7: Strategic Business Recommendation
    rec = BusinessRecommender.generate_recommendation(question, plan, insight, result_df)
    assert "finding" in rec and rec["finding"]
    assert "business_impact" in rec and rec["business_impact"]
    assert "recommended_action" in rec and rec["recommended_action"]
