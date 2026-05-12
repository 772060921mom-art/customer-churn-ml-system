# Reproducibility Guide

This guide explains how to reproduce the full project from a clean environment.

## 1. Create Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 3. Download Dataset

```bash
python scripts/download_data.py
```

Expected file:

```text
data/raw/Telco-Customer-Churn.csv
```

## 4. Train Models

```bash
python -m src.train
```

Expected outputs:

```text
models/best_model.joblib
outputs/metrics_summary.csv
outputs/predictions_test.csv
outputs/best_model_metadata.json
figures/model_comparison.png
```

## 5. Run Error Analysis

```bash
python -m src.error_analysis
```

Expected outputs:

```text
outputs/error_analysis.csv
outputs/error_summary.json
figures/error_type_distribution.png
```

## 6. Run Tests

```bash
pytest tests -q
```

## 7. Start API

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000/docs
```

## 8. Start UI

```bash
streamlit run app/streamlit_app.py
```

Open:

```text
http://localhost:8501
```

## Reproducibility Notes

- The train/test split uses a fixed random seed from `src/config.py`.
- Model artifacts are generated locally and are not required to be committed.
- If the dataset source changes, results may differ slightly.
