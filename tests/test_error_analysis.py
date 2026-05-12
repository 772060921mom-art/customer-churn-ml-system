import pandas as pd

from src.error_analysis import (
    add_error_features,
    compute_overall_error_summary,
    error_by_group,
    get_high_confidence_errors,
    summarize_error_types,
)


def sample_predictions():
    return pd.DataFrame(
        {
            "Contract": ["Month-to-month", "One year", "Month-to-month", "Two year"],
            "tenure": [3, 30, 8, 60],
            "MonthlyCharges": [80.0, 55.0, 95.0, 40.0],
            "TotalCharges": [240.0, 1650.0, 760.0, 2400.0],
            "actual_churn": [1, 0, 0, 1],
            "predicted_churn": [1, 0, 1, 0],
            "churn_probability": [0.88, 0.20, 0.82, 0.12],
        }
    )


def test_add_error_features_classifies_outcomes():
    df = add_error_features(sample_predictions())
    assert list(df["error_type"]) == ["TP", "TN", "FP", "FN"]
    assert df["is_error"].sum() == 2
    assert "tenure_group" in df.columns
    assert "prediction_confidence" in df.columns


def test_error_summary_counts_fp_fn():
    df = add_error_features(sample_predictions())
    summary = compute_overall_error_summary(df)
    assert summary["false_positives"] == 1
    assert summary["false_negatives"] == 1
    assert summary["total_errors"] == 2


def test_group_summary_contains_rates():
    df = add_error_features(sample_predictions())
    grouped = error_by_group(df, "Contract")
    assert {"error_rate", "false_negative_rate", "false_positive_rate"}.issubset(grouped.columns)


def test_high_confidence_errors():
    df = add_error_features(sample_predictions())
    errors = get_high_confidence_errors(df, threshold=0.7)
    assert len(errors) == 2
    assert set(errors["error_type"]) == {"FP", "FN"}
