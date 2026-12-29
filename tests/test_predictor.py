"""
Unit tests for the ML Churn Risk Predictor module.
"""

import pandas as pd
import pytest

from app.agents.predictor import ChurnRiskPredictor
from app.agents.profiler import DataProfiler


def test_predictor_on_sample_telecom_data():
    raw_df = pd.read_csv("data/telco_churn.csv")
    df = DataProfiler.clean_dataset(raw_df)
    profile = DataProfiler.profile_dataframe(df)

    result = ChurnRiskPredictor.train_and_predict(df, profile, top_n_customers=10, top_n_drivers=8)

    metrics = result["metrics"]
    assert 0.5 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["accuracy_pct"] <= 100.0
    assert 0.0 <= metrics["precision_pct"] <= 100.0
    assert 0.0 <= metrics["recall_pct"] <= 100.0

    summary = result["risk_summary"]
    assert summary["high_risk"] + summary["medium_risk"] + summary["low_risk"] == summary["active_customers"]

    assert len(result["top_drivers"]) == 8
    assert result["drivers_chart"] is not None
    assert len(result["at_risk_df"]) == 10
    assert "Churn Risk %" in result["at_risk_df"].columns
    assert "Risk Tier" in result["at_risk_df"].columns


def test_predictor_missing_churn_column_raises():
    df = pd.DataFrame({"a": [1, 2, 3] * 10, "b": ["x", "y", "z"] * 10})
    profile = DataProfiler.profile_dataframe(df)

    with pytest.raises(ValueError, match="Churn"):
        ChurnRiskPredictor.train_and_predict(df, profile)
