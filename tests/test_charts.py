"""
Tests for Visualization Generator Module.
"""

import pytest
import pandas as pd
from app.visualization.charts import ChartGenerator

@pytest.fixture
def sample_result():
    return pd.DataFrame({
        "Contract": ["Month-to-month", "One year", "Two year"],
        "customer_count": [1000, 500, 400],
        "churn_count": [400, 60, 15],
        "churn_rate_pct": [40.0, 12.0, 3.75]
    })

def test_bar_chart_generation(sample_result):
    plan = {
        "recommended_visualization": {
            "type": "bar",
            "x_axis": "Contract",
            "y_axis": "churn_rate_pct",
            "title": "Contract Churn"
        }
    }
    fig = ChartGenerator.create_chart(sample_result, plan)
    assert fig is not None
    assert len(fig.data) > 0
    assert fig.data[0].type == "bar"

def test_line_chart_generation(sample_result):
    plan = {
        "recommended_visualization": {
            "type": "line",
            "x_axis": "Contract",
            "y_axis": "churn_rate_pct",
            "title": "Contract Trend"
        }
    }
    fig = ChartGenerator.create_chart(sample_result, plan)
    assert fig is not None
    assert len(fig.data) > 0

def test_empty_chart():
    empty_df = pd.DataFrame()
    fig = ChartGenerator.create_chart(empty_df, {})
    assert fig is None
