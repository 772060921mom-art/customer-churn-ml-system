# API Usage Guide

This project exposes the trained churn prediction model through FastAPI.

## Prerequisites

Run the full training pipeline first, because the API needs `models/best_model.joblib`:

```bash
python scripts/download_data.py
python -m src.train
```

or:

```bash
make download
make train
```

## Start the API

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

or:

```bash
make api
```

Open the interactive documentation:

```text
http://127.0.0.1:8000/docs
```

## Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API landing page |
| GET | `/health` | Check service status and whether the model file exists |
| GET | `/model-info` | Return metadata about the trained best model |
| GET | `/sample` | Return a valid sample payload |
| POST | `/predict` | Predict churn for one customer |

## Example request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
    "TotalCharges": 1026.0
  }'
```

## Example response

```json
{
  "customerID": "sample-001",
  "prediction": "Churn",
  "churn_probability": 0.812346,
  "risk_level": "High",
  "model_version": "1.0.0",
  "best_model": "logistic_regression"
}
```

## Notes

- The API expects the same feature names used by the original Telco dataset.
- The model must be trained before `/predict` can work.
- If the model is missing, `/predict` returns HTTP 503 with instructions to run `python -m src.train`.
- Category validation is strict. Invalid values such as `"Weekly"` for `Contract` return HTTP 422.
