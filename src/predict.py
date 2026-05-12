"""Prediction utilities for the saved churn model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR, OUTPUTS_DIR


def load_best_model(model_path: Path | None = None):
    """Load the saved best model pipeline."""
    if model_path is None:
        model_path = MODELS_DIR / "best_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run: python -m src.train")
    return joblib.load(model_path)


def probability_to_risk(probability: float) -> str:
    """Map churn probability to a simple risk level."""
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def predict_one(customer_features: dict[str, Any], model=None) -> dict[str, Any]:
    """Predict churn for a single customer dictionary."""
    if model is None:
        model = load_best_model()
    X = pd.DataFrame([customer_features])
    X = X.where(pd.notnull(X), np.nan)
    probability = float(model.predict_proba(X)[:, 1][0])
    prediction_label = "Churn" if probability >= 0.5 else "No Churn"
    return {
        "prediction": prediction_label,
        "churn_probability": probability,
        "risk_level": probability_to_risk(probability),
    }
