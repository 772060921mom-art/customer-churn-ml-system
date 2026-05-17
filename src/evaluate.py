"""Evaluation utilities for classification models."""

from __future__ import annotations

import warnings

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate


def get_positive_probabilities(model, X) -> pd.Series:
    """Return probability for class 1 when available."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
        return pd.Series(probs, index=getattr(X, "index", None))
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        # Min-max normalize as a fallback. This is not calibrated probability.
        score_min, score_max = scores.min(), scores.max()
        if score_max == score_min:
            probs = [0.5] * len(scores)
        else:
            probs = (scores - score_min) / (score_max - score_min)
        return pd.Series(probs, index=getattr(X, "index", None))
    raise TypeError("Model does not expose predict_proba or decision_function.")


def compute_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    """Compute core binary classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def evaluate_fitted_model(model, X_test, y_test) -> tuple[dict[str, float], dict[str, Any], pd.Series, pd.Series]:
    """Evaluate a fitted model and return metrics, report, predictions, probabilities."""
    y_pred = pd.Series(model.predict(X_test), index=y_test.index, name="predicted_churn")
    y_prob = get_positive_probabilities(model, X_test).rename("churn_probability")
    metrics = compute_metrics(y_test, y_pred, y_prob)
    report = classification_report(y_test, y_pred, labels=[0, 1], target_names=["No Churn", "Churn"], output_dict=True, zero_division=0)
    return metrics, report, y_pred, y_prob


def run_cross_validation(model, X, y, scoring: list[str] | None = None, cv_splits: int = 5, random_state: int = 42) -> dict[str, float]:
    """Run stratified cross-validation and return mean/std scores."""
    if scoring is None:
        scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    results = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    summary: dict[str, float] = {}
    for metric in scoring:
        values = results[f"test_{metric}"]
        summary[f"cv_{metric}_mean"] = float(values.mean())
        summary[f"cv_{metric}_std"] = float(values.std())
    return summary


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def plot_model_comparison(metrics_df: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart comparing core metrics across models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_to_plot = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    required_cols = {"model", *metrics_to_plot}
    missing_cols = required_cols - set(metrics_df.columns)

    if missing_cols:
        raise ValueError(f"Missing columns for model comparison plot: {sorted(missing_cols)}")

    plot_df = metrics_df.set_index("model")[metrics_to_plot]
    ax = plot_df.plot(kind="bar", figsize=(11, 6))
    ax.set_title("Model Performance Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(ax.figure)


def plot_confusion_matrix(model, X_test, y_test, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, labels=[0, 1], normalize="true", display_labels=["No Churn", "Churn"], ax=ax)
    ax.set_title("Confusion Matrix — Best Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curve(model, X_test, y_test, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X_test, y_test,pos_label=1, ax=ax)
    ax.set_title("ROC Curve — Best Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall_curve(model, X_test, y_test, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test,pos_label=1, ax=ax)
    ax.set_title("Precision-Recall Curve — Best Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)



def save_feature_importance(model, output_csv: Path, output_png: Path, top_n: int = 20) -> None:

    """Save feature importance or coefficient magnitude for the fitted pipeline.

    Supports estimators with `feature_importances_` and linear models with `coef_`.
    If feature names cannot be recovered, the function exits silently.
    """
    
    try:
        preprocessor = model.named_steps["preprocessor"]
        estimator = model.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()
    except Exception as exc:
        warnings.warn(f"Could not recover feature names for feature importance: {exc}")
        return

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        value_name = "importance"
    elif hasattr(estimator, "coef_"):
        values = abs(estimator.coef_[0])
        value_name = "absolute_coefficient"
    else:
        warnings.warn(
            f"Estimator {type(estimator).__name__} does not expose feature_importances_ or coef_."
        )
        return

    if len(feature_names) != len(values):
        warnings.warn(
            f"Feature names count ({len(feature_names)}) does not match importance values count ({len(values)})."
        )
        return

    importance_df = pd.DataFrame({"feature": feature_names, value_name: values})
    importance_df = importance_df.sort_values(value_name, ascending=False).head(top_n)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    importance_df.to_csv(output_csv, index=False)

    ax = importance_df.sort_values(value_name).plot(
        kind="barh",
        x="feature",
        y=value_name,
        figsize=(10, 7),
        legend=False,
    )
    ax.set_title("Top Feature Contributions — Best Model")
    ax.set_xlabel(value_name.replace("_", " ").title())
    ax.set_ylabel("Feature")

    plt.tight_layout()
    plt.savefig(output_png, dpi=180, bbox_inches="tight")
    plt.close(ax.figure)
    
