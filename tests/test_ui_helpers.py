from src.ui_helpers import build_customer_payload, estimate_total_charges, get_retention_recommendation


def test_estimate_total_charges_uses_given_value():
    assert estimate_total_charges(12, 50.0, 700.0) == 700.0


def test_estimate_total_charges_falls_back_to_tenure_times_monthly():
    assert estimate_total_charges(10, 40.0, None) == 400.0


def test_recommendations_follow_probability_bands():
    assert "Low priority" in get_retention_recommendation(0.20)
    assert "Medium priority" in get_retention_recommendation(0.50)
    assert "High priority" in get_retention_recommendation(0.80)


def test_build_customer_payload_uses_original_dataset_column_names():
    payload = build_customer_payload(
        customer_id=" abc ",
        gender="Female",
        senior_citizen=0,
        partner="Yes",
        dependents="No",
        tenure=12,
        phone_service="Yes",
        multiple_lines="No",
        internet_service="Fiber optic",
        online_security="No",
        online_backup="Yes",
        device_protection="No",
        tech_support="No",
        streaming_tv="Yes",
        streaming_movies="Yes",
        contract="Month-to-month",
        paperless_billing="Yes",
        payment_method="Electronic check",
        monthly_charges=85.5,
        total_charges=None,
    )
    assert payload["customerID"] == "abc"
    assert payload["SeniorCitizen"] == 0
    assert payload["MonthlyCharges"] == 85.5
    assert payload["TotalCharges"] == 1026.0
    assert "Contract" in payload
