"""Small helper functions used by the Streamlit user interface.

Keeping these functions outside the Streamlit script makes the UI easier to test
and keeps business logic reusable.
"""

from __future__ import annotations

from typing import Any


def estimate_total_charges(tenure: int, monthly_charges: float, total_charges: float | None) -> float:
    """Return a safe TotalCharges value for prediction forms.

    In the original dataset, very new customers may have a blank TotalCharges
    value. For the interactive UI, users often leave this field empty. A simple
    practical fallback is tenure * monthly charges. The model pipeline can also
    impute missing values, but an explicit estimate makes the UI behavior more
    transparent.
    """
    if total_charges is not None and total_charges >= 0:
        return float(total_charges)
    return float(max(tenure, 0) * max(monthly_charges, 0.0))


def get_retention_recommendation(probability: float) -> str:
    """Map churn probability to a business-friendly retention recommendation."""
    if probability >= 0.70:
        return (
            "High priority: contact the customer quickly, review pain points, "
            "and consider a tailored retention offer."
        )
    if probability >= 0.40:
        return (
            "Medium priority: monitor the account, check service satisfaction, "
            "and offer proactive support if needed."
        )
    return (
        "Low priority: maintain normal service quality and continue regular engagement."
    )


def build_customer_payload(
    *,
    customer_id: str | None,
    gender: str,
    senior_citizen: int,
    partner: str,
    dependents: str,
    tenure: int,
    phone_service: str,
    multiple_lines: str,
    internet_service: str,
    online_security: str,
    online_backup: str,
    device_protection: str,
    tech_support: str,
    streaming_tv: str,
    streaming_movies: str,
    contract: str,
    paperless_billing: str,
    payment_method: str,
    monthly_charges: float,
    total_charges: float | None,
) -> dict[str, Any]:
    """Build a customer payload with column names matching the Telco dataset."""
    safe_customer_id = customer_id.strip() if customer_id else None
    return {
        "customerID": safe_customer_id or None,
        "gender": gender,
        "SeniorCitizen": int(senior_citizen),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": estimate_total_charges(tenure, monthly_charges, total_charges),
    }
