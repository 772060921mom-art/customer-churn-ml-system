"""Pydantic request and response schemas for the churn prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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
    MonthlyCharges: float = Field(gt=0, description="Monthly recurring charge. Must be positive for an active account.")
    TotalCharges: float | None = Field(default=None, ge=0, description="Can be null only for brand-new customers with tenure = 0.")

    @field_validator("customerID")
    @classmethod
    def normalize_customer_id(cls, value: str | None) -> str | None:
        """Strip optional customer identifiers and treat blank IDs as missing."""
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("SeniorCitizen", mode="before")
    @classmethod
    def reject_boolean_senior_citizen(cls, value):
        """Reject true/false values; the original dataset uses explicit 0/1 coding."""
        if isinstance(value, bool):
            raise ValueError("SeniorCitizen must be encoded as 0 or 1, not true/false.")
        return value

    @model_validator(mode="after")
    def validate_service_consistency(self) -> "CustomerInput":
        """Validate logical consistency between service-related fields.

        These checks protect the model from impossible customer profiles such as
        a customer with no phone service but multiple active phone lines, or a
        customer with no internet service but active internet add-ons.
        """
        if self.PhoneService == "No" and self.MultipleLines != "No phone service":
            raise ValueError(
                "MultipleLines must be 'No phone service' when PhoneService is 'No'."
            )

        if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
            raise ValueError(
                "MultipleLines cannot be 'No phone service' when PhoneService is 'Yes'."
            )

        internet_dependent_fields = (
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        )

        if self.InternetService == "No":
            invalid_fields = [
                field_name
                for field_name in internet_dependent_fields
                if getattr(self, field_name) != "No internet service"
            ]
            if invalid_fields:
                raise ValueError(
                    "When InternetService is 'No', the following fields must be "
                    f"'No internet service': {invalid_fields}."
                )

        if self.InternetService != "No":
            invalid_fields = [
                field_name
                for field_name in internet_dependent_fields
                if getattr(self, field_name) == "No internet service"
            ]
            if invalid_fields:
                raise ValueError(
                    "When InternetService is 'DSL' or 'Fiber optic', the following fields "
                    f"cannot be 'No internet service': {invalid_fields}."
                )

        if self.PhoneService == "No" and self.InternetService == "No":
            raise ValueError(
                "At least one active core service is required: PhoneService must be 'Yes' "
                "or InternetService must be 'DSL'/'Fiber optic'."
            )

        return self

    @model_validator(mode="after")
    def validate_charge_consistency(self) -> "CustomerInput":
        """Validate logical consistency between tenure and total charges.

        The Telco churn dataset represents very new customers with tenure = 0
        and missing/zero TotalCharges. For customers with positive tenure, a
        non-null positive TotalCharges value is expected.
        """
        if self.tenure == 0:
            if self.TotalCharges not in (None, 0):
                raise ValueError(
                    "TotalCharges must be null or 0 when tenure is 0."
                )
            return self

        if self.TotalCharges is None:
            raise ValueError(
                "TotalCharges cannot be null when tenure is greater than 0."
            )

        if self.TotalCharges <= 0:
            raise ValueError(
                "TotalCharges must be greater than 0 when tenure is greater than 0."
            )

        return self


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
