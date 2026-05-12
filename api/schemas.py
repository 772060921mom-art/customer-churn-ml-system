"""Pydantic request and response schemas for the churn prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]


class CustomerInput(BaseModel):
    """Single customer record expected by the saved sklearn pipeline.

    Field names intentionally match the original Telco dataset columns so the
    API can pass data directly to the trained preprocessing pipeline.
    """

    model_config = ConfigDict(extra="forbid")

    customerID: str | None = Field(default=None, description="Optional customer identifier for traceability.")
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1] = Field(description="0 = not senior citizen, 1 = senior citizen.")
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, description="Number of months the customer has stayed with the company.")
    PhoneService: YesNo
    MultipleLines: Literal["No", "Yes", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No", "Yes", "No internet service"]
    OnlineBackup: Literal["No", "Yes", "No internet service"]
    DeviceProtection: Literal["No", "Yes", "No internet service"]
    TechSupport: Literal["No", "Yes", "No internet service"]
    StreamingTV: Literal["No", "Yes", "No internet service"]
    StreamingMovies: Literal["No", "Yes", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(default=None, ge=0, description="Can be null for very new customers.")


class PredictionResponse(BaseModel):
    """API response returned by /predict."""

    customerID: str | None = None
    prediction: Literal["Churn", "No Churn"]
    churn_probability: float = Field(ge=0, le=1)
    risk_level: Literal["Low", "Medium", "High"]
    model_version: str
    best_model: str | None = None


class HealthResponse(BaseModel):
    """API health response."""

    status: Literal["ok"]
    model_available: bool
    model_path: str


class ErrorResponse(BaseModel):
    """Standard API error response."""

    detail: str
