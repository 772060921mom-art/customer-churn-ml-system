"""FastAPI prediction service for the Customer Churn ML system.

Run from the project root after training the model:
    uvicorn api.main:app --reload

or:
    make api
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status

from api.schemas import CustomerInput, HealthResponse, PredictionResponse
from src.config import MODELS_DIR, OUTPUTS_DIR
from src.predict import load_best_model, predict_one

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = OUTPUTS_DIR / "best_model_metadata.json"

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0",
    description=(
        "A FastAPI service that serves the saved best_model.joblib pipeline "
        "for telecom customer churn prediction."
    ),
)


@lru_cache(maxsize=1)
def get_model():
    """Load and cache the saved model pipeline."""
    try:
        return load_best_model(MODEL_PATH)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Model artifact not found. Train the model first with: "
                "python -m src.train"
            ),
        ) from exc


@lru_cache(maxsize=1)
def get_model_metadata() -> dict[str, Any]:
    """Load model metadata if available."""
    if not METADATA_PATH.exists():
        return {
            "model_version": "unknown",
            "best_model": None,
            "metadata_available": False,
        }
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    metadata["metadata_available"] = True
    return metadata


def sample_customer_payload() -> dict[str, Any]:
    """Return a valid example request body for documentation and tests."""
    return {
        "customerID": "sample-001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 1026.0,
    }


@app.get("/")
def root() -> dict[str, Any]:
    """Basic API landing endpoint."""
    return {
        "message": "Customer Churn Prediction API",
        "version": app.version,
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "sample_payload": "/sample",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and model artifact availability."""
    return HealthResponse(
        status="ok",
        model_available=MODEL_PATH.exists(),
        model_path=str(MODEL_PATH),
    )


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return metadata about the trained model."""
    metadata = get_model_metadata()
    allowed_keys = [
        "project",
        "model_version",
        "best_model",
        "selection_rule",
        "target",
        "test_size",
        "random_state",
        "trained_at_utc",
        "metrics",
        "metadata_available",
    ]
    return {key: metadata.get(key) for key in allowed_keys if key in metadata}


@app.get("/sample")
def sample() -> dict[str, Any]:
    """Return a valid sample customer payload for POST /predict."""
    return sample_customer_payload()


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(payload: CustomerInput) -> PredictionResponse:
    """Predict churn risk for one customer."""
    model = get_model()
    metadata = get_model_metadata()

    customer_id = payload.customerID
    features = payload.model_dump(exclude={"customerID"})

    try:
        result = predict_one(features, model=model)
    except Exception as exc:  # defensive API boundary
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    return PredictionResponse(
        customerID=customer_id,
        prediction=result["prediction"],
        churn_probability=round(float(result["churn_probability"]), 6),
        risk_level=result["risk_level"],
        model_version=str(metadata.get("model_version", "unknown")),
        best_model=metadata.get("best_model"),
    )
