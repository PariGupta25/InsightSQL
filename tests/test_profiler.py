"""
Tests for Data Profiler Module.
"""

import pytest
import pandas as pd
import numpy as np
from app.agents.profiler import DataProfiler

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "customerID": ["001", "002", "003", "004", "005"],
        "tenure": [1, 12, 24, 48, 72],
        "Contract": ["Month-to-month", "Month-to-month", "One year", "Two year", "Two year"],
        "MonthlyCharges": [29.85, 56.95, 53.85, 42.30, 70.70],
        "TotalCharges": ["29.85", "683.4", " ", "2030.4", "5090.4"],  # Contains blank space
        "Churn": ["Yes", "Yes", "No", "No", "No"]
    })

def test_profiler_cleaning(sample_df):
    cleaned = DataProfiler.clean_dataset(sample_df)
    # TotalCharges with spaces should be converted to float with NaN
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned["TotalCharges"].isna().sum() == 1

def test_profiler_standard_dataset(sample_df):
    profile = DataProfiler.profile_dataframe(sample_df)
    assert profile["total_rows"] == 5
    assert profile["total_columns"] == 6
    assert profile["duplicate_rows"] == 0
    assert "Churn" in profile["columns_summary"]
    
    target_info = profile["target_info"]
    assert target_info is not None
    assert target_info["column_name"] == "Churn"
    assert target_info["positive_value"] == "Yes"
    assert target_info["churn_count"] == 2
    assert target_info["baseline_churn_rate_pct"] == 40.0

def test_profiler_empty_dataset():
    empty_df = pd.DataFrame()
    profile = DataProfiler.profile_dataframe(empty_df)
    assert profile["total_rows"] == 0
    assert profile["target_info"] is None
    assert profile["missing_cells"] == 0

def test_profiler_duplicate_detection():
    df_dup = pd.DataFrame({
        "id": [1, 1, 2],
        "Churn": ["No", "No", "Yes"]
    })
    profile = DataProfiler.profile_dataframe(df_dup)
    assert profile["duplicate_rows"] == 1

def test_profiler_missing_churn_column():
    df_no_churn = pd.DataFrame({
        "Product": ["A", "B", "C"],
        "Sales": [100, 200, 300]
    })
    profile = DataProfiler.profile_dataframe(df_no_churn)
    assert profile["total_rows"] == 3
    assert profile["target_info"] is None

def test_profiler_all_nulls():
    df_nulls = pd.DataFrame({
        "col1": [np.nan, np.nan],
        "col2": [np.nan, np.nan]
    })
    profile = DataProfiler.profile_dataframe(df_nulls)
    assert profile["missing_cells"] == 4
    assert profile["missing_cells_pct"] == 100.0

