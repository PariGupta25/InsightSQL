"""
Tests for Result Validator Module.
"""

import pytest
import pandas as pd
from app.validation.validator import ResultValidator

@pytest.fixture
def base_context():
    source_df = pd.DataFrame({
        "Contract": ["Month-to-month", "One year", "Two year"],
        "Churn": ["Yes", "No", "No"]
    })
    plan = {
        "business_question": "Test question",
        "objective": "Test objective"
    }
    profile = {
        "target_info": {"column_name": "Churn", "positive_value": "Yes", "churn_count": 1}
    }
    return source_df, plan, profile

def test_validator_pass(base_context):
    source_df, plan, profile = base_context
    valid_result = pd.DataFrame({
        "Contract": ["Month-to-month", "One year", "Two year"],
        "customer_count": [1, 1, 1],
        "churn_count": [1, 0, 0],
        "churn_rate_pct": [100.0, 0.0, 0.0]
    })
    report = ResultValidator.validate(valid_result, plan, source_df, profile)
    assert report["status"] == "PASS"
    assert len(report["issues"]) == 0

def test_validator_empty_result(base_context):
    source_df, plan, profile = base_context
    empty_result = pd.DataFrame()
    report = ResultValidator.validate(empty_result, plan, source_df, profile)
    assert report["status"] == "FAIL"
    assert any("empty" in issue.lower() for issue in report["issues"])

def test_validator_out_of_bounds_percentage(base_context):
    source_df, plan, profile = base_context
    invalid_result = pd.DataFrame({
        "Contract": ["Month-to-month"],
        "customer_count": [100],
        "churn_count": [150],
        "churn_rate_pct": [150.0]  # Greater than 100%
    })
    report = ResultValidator.validate(invalid_result, plan, source_df, profile)
    assert report["status"] == "FAIL"
    assert any("outside [0, 100]" in issue for issue in report["issues"])

def test_validator_negative_count(base_context):
    source_df, plan, profile = base_context
    invalid_result = pd.DataFrame({
        "Contract": ["Month-to-month"],
        "customer_count": [-5],
        "churn_count": [0],
        "churn_rate_pct": [0.0]
    })
    report = ResultValidator.validate(invalid_result, plan, source_df, profile)
    assert report["status"] == "FAIL"
    assert any("negative" in issue.lower() for issue in report["issues"])

def test_validator_churn_exceeds_total(base_context):
    source_df, plan, profile = base_context
    invalid_result = pd.DataFrame({
        "Contract": ["Month-to-month"],
        "customer_count": [10],
        "churn_count": [25],
        "churn_rate_pct": [50.0]  # Even if rate was disguised
    })
    report = ResultValidator.validate(invalid_result, plan, source_df, profile)
    assert report["status"] == "FAIL"
    assert any("exceeds" in issue.lower() for issue in report["issues"])

def test_validator_division_by_zero_infinity(base_context):
    source_df, plan, profile = base_context
    import numpy as np
    invalid_result = pd.DataFrame({
        "Contract": ["Month-to-month"],
        "customer_count": [0],
        "churn_rate_pct": [np.inf]
    })
    report = ResultValidator.validate(invalid_result, plan, source_df, profile)
    assert report["status"] == "FAIL"
    assert any("infinite" in issue.lower() for issue in report["issues"])

def test_validator_recalculation_mismatch(base_context):
    source_df, plan, profile = base_context
    invalid_result = pd.DataFrame({
        "Contract": ["Month-to-month"],
        "customer_count": [100],
        "churn_count": [20],
        "churn_rate_pct": [75.0]  # True rate is 20.0%, reported 75.0%
    })
    report = ResultValidator.validate(invalid_result, plan, source_df, profile)
    assert report["status"] == "FAIL"
    assert any("mismatch" in issue.lower() for issue in report["issues"])

