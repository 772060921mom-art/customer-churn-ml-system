# Customer Churn Prediction — End-to-End Machine Learning System

A complete machine learning project for predicting telecom customer churn. The project covers data acquisition, exploratory analysis, preprocessing, model training, model comparison, error analysis, FastAPI deployment, Streamlit UI, testing, and a final report.

This repository is designed as a final academic/portfolio submission. It is intentionally structured as a reproducible software project, not only as a notebook.

---

## Project Overview

- **Problem type:** Supervised binary classification
- **Target variable:** `Churn`
- **Positive class:** `Yes` → customer churned
- **Business goal:** identify customers likely to leave so a retention team can act earlier
- **Primary model-selection metric:** F1-score
- **Secondary metric:** Recall
- **Tie-breaker:** ROC-AUC
- **Deployment:** FastAPI prediction service + Streamlit user interface

---

## Dataset

The project uses the IBM Telco Customer Churn sample dataset.

Run the download script from the project root:

```bash
python scripts/download_data.py
```

The raw dataset will be saved to:

```text
data/raw/Telco-Customer-Churn.csv
```

See:

```text
data/data_source.md
cards/data_card.md
```

---

## Repository Structure

```text
customer-churn-ml-system/
├── api/                      # FastAPI prediction service
├── app/                      # Streamlit user interface
├── cards/                    # data card and model card
├── data/                     # raw and processed data folders
├── docs/                     # usage guides and submission documentation
├── figures/                  # generated plots
├── models/                   # saved model artifacts generated after training
├── notebooks/                # EDA, model comparison, and error analysis notebooks
├── outputs/                  # generated metrics, predictions, and analysis files
├── reports/                  # final DOCX and PDF report
├── scripts/                  # utility scripts
├── src/                      # reusable Python source code
├── tests/                    # automated tests
├── .github/workflows/        # optional GitHub Actions test workflow
├── .gitignore
├── CHANGELOG.md
├── LICENSE
├── Makefile
├── PROJECT_STATUS.md
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

or:

```bash
make install
```

### 3. Download data

```bash
make download
```

or:

```bash
python scripts/download_data.py
```

### 4. Train and compare models

```bash
make train
```

or:

```bash
python -m src.train
```

This trains and compares:

1. Logistic Regression
2. Random Forest Classifier
3. Gradient Boosting Classifier

Generated artifacts include:

```text
models/best_model.joblib
outputs/metrics_summary.csv
outputs/classification_reports.json
outputs/predictions_test.csv
outputs/best_model_metadata.json
figures/model_comparison.png
figures/confusion_matrix_best_model.png
figures/roc_curve.png
figures/precision_recall_curve.png
figures/feature_importance_best_model.png
```

### 5. Run error analysis

```bash
make error-analysis
```

or:

```bash
python -m src.error_analysis
```

This analyzes false positives, false negatives, high-confidence mistakes, and error patterns by key business features.

### 6. Run tests

```bash
make test
```

or:

```bash
pytest tests -q
```

Expected result after Phase 7:

```text
All tests passed
```

### 7. Start the FastAPI service

```bash
make api
```

Then open:

```text
http://127.0.0.1:8000/docs
```

Main endpoints:

```text
GET  /
GET  /health
GET  /model-info
GET  /sample
POST /predict
```

### 8. Start the Streamlit app

```bash
make app
```

Then open the local Streamlit URL, usually:

```text
http://localhost:8501
```

---

## Reproduce the Full Project Locally

From a clean copy of the repository:

```bash
make install
make download
make train
make error-analysis
make test
make report
```

Then run either deployment interface:

```bash
make api
```

or:

```bash
make app
```

---

## Notebooks

```text
notebooks/01_data_understanding_eda.ipynb
notebooks/02_model_training_comparison.ipynb
notebooks/03_error_analysis.ipynb
```

The notebooks are explanatory, but the main project workflow is implemented in reusable Python modules under `src/`.

---

## Model Selection

The project does not select the model using Accuracy alone. In churn prediction, missing real churners can be more expensive than flagging extra customers for retention.

Selection rule:

1. highest F1-score;
2. highest Recall if F1 is tied;
3. highest ROC-AUC if Recall is tied.

In the recorded metrics used for the report, Logistic Regression was selected because it achieved the strongest F1/Recall trade-off for the churn-detection objective.

---

## Final Report

The final report is available in:

```text
reports/Customer_Churn_Final_Report.docx
reports/Customer_Churn_Final_Report.pdf
```

To regenerate the report after rerunning the project:

```bash
make report
```

---

## GitHub Submission Notes

Before uploading to GitHub:

1. Do not upload `.venv/`.
2. Do not upload `__pycache__/`.
3. Do not upload private/local files.
4. Large generated model artifacts are ignored by default through `.gitignore`.
5. Include the report, source code, notebooks, tests, and documentation.

See:

```text
docs/github_upload_guide.md
docs/submission_checklist.md
docs/reproducibility.md
```

---

## License

This project is provided under the license included in `LICENSE`.
