"""
Tests for Execution Engine Module.
"""

import pytest
import pandas as pd
from app.execution.executor import ExecutionEngine

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Contract": ["Month-to-month", "Month-to-month", "One year", "Two year"],
        "MonthlyCharges": [70.0, 80.0, 50.0, 60.0],
        "Churn": ["Yes", "No", "No", "No"]
    })

def test_successful_sql_execution(sample_df):
    sql = """
    SELECT 
        Contract, 
        COUNT(*) AS customer_count,
        COUNT(CASE WHEN Churn = 'Yes' THEN 1 END) AS churn_count
    FROM churn_data
    GROUP BY Contract
    ORDER BY customer_count DESC;
    """
    success, res_df, err, elapsed = ExecutionEngine.execute_sql(sql, sample_df)
    assert success is True
    assert err is None
    assert res_df is not None
    assert len(res_df) == 3
    assert "customer_count" in res_df.columns
    assert elapsed > 0

def test_sql_syntax_error(sample_df):
    bad_sql = "SELECT NonExistentColumn FROM churn_data;"
    success, res_df, err, elapsed = ExecutionEngine.execute_sql(bad_sql, sample_df)
    assert success is False
    assert res_df is None
    assert err is not None
    assert "NonExistentColumn" in err

def test_execute_with_retry(sample_df):
    plan = {
        "business_question": "Which contract has highest churn?",
        "objective": "Analyze churn by contract",
        "relevant_columns": ["Contract", "Churn"],
        "metrics": ["churn_rate_pct"],
        "required_groupings": ["Contract"],
        "analysis_steps": ["Group by contract"],
        "recommended_visualization": {"type": "bar", "x_axis": "Contract", "y_axis": "churn_rate_pct"},
        "assumptions": []
    }
    profile = {
        "columns_summary": {
            "Contract": {"is_categorical": True},
            "MonthlyCharges": {"is_categorical": False},
            "Churn": {"is_categorical": True}
        },
        "target_info": {
            "column_name": "Churn",
            "positive_value": "Yes"
        }
    }
    result = ExecutionEngine.execute_with_retry(plan, profile, sample_df, max_retries=3)
    assert result["status"] == "SUCCESS"
    assert result["row_count"] > 0
    assert result["attempts"] >= 1
