"""Train and compare multiple churn prediction models.

Run from project root:
    python -m src.train
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .config import FIGURES_DIR, MODELS_DIR, OUTPUTS_DIR, PROCESSED_DATA_PATH, RANDOM_STATE, RAW_DATA_PATH, TEST_SIZE
from .data_loader import load_raw_data
from .evaluate import (
    evaluate_fitted_model,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_precision_recall_curve,
    plot_roc_curve,
    run_cross_validation,
    save_json,
    save_feature_importance,
)
from .preprocessing import build_model_pipeline, get_feature_options, prepare_features_and_target


def get_candidate_models() -> dict[str, object]:
    """Return candidate algorithms for the project."""
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def select_best_model(metrics_df: pd.DataFrame) -> str:
    """Select the best model using a transparent business-focused rule.

    Primary metric: F1-score.
    Secondary metric: Recall.
    Tie-breaker: ROC-AUC.
    """
    required_cols  = {"model", "f1", "recall", "roc_auc"}
    missing = required_cols  - set(metrics_df.columns)

    if metrics_df.empty:
        raise ValueError("metrics_df is empty. No models were evaluated.")
    
    if missing:
        raise ValueError(f"Missing required metric columns: {sorted(missing)}")
    
    ranked = metrics_df.sort_values(["f1", "recall", "roc_auc"], ascending=False).reset_index(drop=True)
    return str(ranked.loc[0, "model"])


def classify_prediction_error(actual: int, predicted: int) -> str:
    if actual == 1 and predicted == 1:
        return "TP"
    if actual == 0 and predicted == 0:
        return "TN"
    if actual == 0 and predicted == 1:
        return "FP"
    return "FN"


def run_training(raw_data_path: Path = RAW_DATA_PATH) -> tuple[pd.DataFrame, str]:
    """Train all models, save artifacts, and return metrics + best model name."""
    if not raw_data_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_data_path}.\n"
            "Run: python scripts/download_data.py"
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(raw_data_path)
    X, y, ids, schema, cleaned_df = prepare_features_and_target(raw_df)
    cleaned_df.to_csv(PROCESSED_DATA_PATH, index=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    metrics_rows: list[dict] = []
    reports: dict[str, dict] = {}
    fitted_models: dict[str, object] = {}

    for model_name, estimator in get_candidate_models().items():
        pipeline = build_model_pipeline(estimator, schema)
        cv_summary = run_cross_validation(pipeline, X_train, y_train, random_state=RANDOM_STATE)
        pipeline.fit(X_train, y_train)

        metrics, report, y_pred, y_prob = evaluate_fitted_model(pipeline, X_test, y_test)
        row = {"model": model_name, **metrics, **cv_summary}
        metrics_rows.append(row)
        reports[model_name] = report
        fitted_models[model_name] = pipeline

        joblib.dump(pipeline, MODELS_DIR / f"{model_name}.joblib")

    metrics_df = pd.DataFrame(metrics_rows).sort_values(["f1", "recall", "roc_auc"], ascending=False)
    best_model_name = select_best_model(metrics_df)
    best_model = fitted_models[best_model_name]
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")

    # Recreate predictions for the best model.
    best_metrics, best_report, best_pred, best_prob = evaluate_fitted_model(best_model, X_test, y_test)
    predictions_df = X_test.copy()
    if ids is not None:
        predictions_df.insert(0, "customerID", ids.loc[X_test.index].values)
    predictions_df["actual_churn"] = y_test.values
    predictions_df["predicted_churn"] = best_pred.values
    predictions_df["churn_probability"] = best_prob.values
    predictions_df["error_type"] = [
        classify_prediction_error(actual, predicted)
        for actual, predicted in zip(predictions_df["actual_churn"], predictions_df["predicted_churn"])
    ]

    metrics_df.to_csv(OUTPUTS_DIR / "metrics_summary.csv", index=False)
    predictions_df.to_csv(OUTPUTS_DIR / "predictions_test.csv", index=False)
    save_json(reports, OUTPUTS_DIR / "classification_reports.json")

    metadata = {
        "project": "Customer Churn Prediction — End-to-End ML System",
        "model_version": "1.0.0",
        "best_model": best_model_name,
        "selection_rule": "Highest F1-score, then highest Recall, then highest ROC-AUC.",
        "target": "Churn encoded as 1 for Yes and 0 for No.",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": best_metrics,
        "numeric_features": schema.numeric_features,
        "categorical_features": schema.categorical_features,
        "categorical_options": get_feature_options(cleaned_df, schema),
    }
    save_json(metadata, OUTPUTS_DIR / "best_model_metadata.json")
    save_json(
        {
            "numeric_features": schema.numeric_features,
            "categorical_features": schema.categorical_features,
            "categorical_options": metadata["categorical_options"],
        },
        OUTPUTS_DIR / "feature_schema.json",
    )

    plot_model_comparison(metrics_df, FIGURES_DIR / "model_comparison.png")
    plot_confusion_matrix(best_model, X_test, y_test, FIGURES_DIR / "confusion_matrix_best_model.png")
    plot_roc_curve(best_model, X_test, y_test, FIGURES_DIR / "roc_curve.png")
    plot_precision_recall_curve(best_model, X_test, y_test, FIGURES_DIR / "precision_recall_curve.png")
    save_feature_importance(
        best_model,
        OUTPUTS_DIR / "feature_importance_best_model.csv",
        FIGURES_DIR / "feature_importance_best_model.png",
    )

    print("Training completed.")
    print(f"Best model: {best_model_name}")
    print(metrics_df.to_string(index=False))
    return metrics_df, best_model_name


def main() -> None:
    run_training()


if __name__ == "__main__":
    main()
