from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app, sample_customer_payload

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "model_available" in payload


def test_sample_endpoint_returns_valid_payload():
    response = client.get("/sample")
    assert response.status_code == 200
    payload = response.json()
    assert payload["Contract"] == "Month-to-month"
    assert payload["MonthlyCharges"] > 0


def test_predict_endpoint_with_mocked_model(monkeypatch):
    class DummyModel:
        pass

    def fake_get_model():
        return DummyModel()

    def fake_get_model_metadata():
        return {"model_version": "test", "best_model": "mock_model"}

    def fake_predict_one(customer_features, model=None):
        assert "customerID" not in customer_features
        assert customer_features["InternetService"] == "Fiber optic"
        return {
            "prediction": "Churn",
            "churn_probability": 0.8123456,
            "risk_level": "High",
        }

    monkeypatch.setattr(api_main, "get_model", fake_get_model)
    monkeypatch.setattr(api_main, "get_model_metadata", fake_get_model_metadata)
    monkeypatch.setattr(api_main, "predict_one", fake_predict_one)

    response = client.post("/predict", json=sample_customer_payload())
    assert response.status_code == 200
    payload = response.json()
    assert payload["prediction"] == "Churn"
    assert payload["risk_level"] == "High"
    assert payload["model_version"] == "test"
    assert payload["best_model"] == "mock_model"


def test_predict_endpoint_rejects_invalid_category():
    bad_payload = sample_customer_payload()
    bad_payload["Contract"] = "Weekly"
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
