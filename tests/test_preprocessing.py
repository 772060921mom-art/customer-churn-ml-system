import pandas as pd

from src.preprocessing import clean_telco_data, prepare_features_and_target


def test_clean_telco_data_converts_total_charges():
    df = pd.DataFrame({
        "customerID": ["1", "2"],
        "gender": [" Female ", "Male"],
        "SeniorCitizen": [0, 1],
        "tenure": [1, 12],
        "MonthlyCharges": [29.85, 56.95],
        "TotalCharges": ["29.85", " "],
        "Contract": ["Month-to-month", "One year"],
        "Churn": ["No", "Yes"],
    })
    cleaned = clean_telco_data(df)
    assert cleaned["gender"].iloc[0] == "Female"
    assert cleaned["TotalCharges"].isna().sum() == 1


def test_prepare_features_and_target_returns_binary_target():
    df = pd.DataFrame({
        "customerID": ["1", "2"],
        "gender": ["Female", "Male"],
        "SeniorCitizen": [0, 1],
        "tenure": [1, 12],
        "MonthlyCharges": [29.85, 56.95],
        "TotalCharges": ["29.85", "120.5"],
        "Contract": ["Month-to-month", "One year"],
        "Churn": ["No", "Yes"],
    })
    X, y, ids, schema, cleaned = prepare_features_and_target(df)
    assert set(y.tolist()) == {0, 1}
    assert "Churn" not in X.columns
    assert "customerID" not in X.columns
    assert "Contract" in schema.categorical_features
