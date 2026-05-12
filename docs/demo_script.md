# Demo Script

Use this script when presenting the project.

## 1. Problem Introduction

This project predicts whether a telecom customer is likely to churn. The business value is to help a retention team identify at-risk customers before they leave.

## 2. Dataset

Show `data/data_source.md` and explain that the dataset is the IBM Telco Customer Churn sample dataset.

## 3. Project Structure

Show that the project is organized into source code, notebooks, API, UI, tests, reports, and documentation.

## 4. Model Training

Run or show:

```bash
make train
```

Explain that the project trains Logistic Regression, Random Forest, and Gradient Boosting.

## 5. Model Evaluation

Open:

```text
outputs/metrics_summary.csv
figures/model_comparison.png
```

Explain why the best model is selected by F1-score and Recall rather than Accuracy alone.

## 6. Error Analysis

Open:

```text
outputs/error_summary.json
figures/error_type_distribution.png
```

Explain false negatives and why they matter in churn prediction.

## 7. API Demo

Run:

```bash
make api
```

Open:

```text
http://127.0.0.1:8000/docs
```

Test `GET /sample`, then use that payload in `POST /predict`.

## 8. UI Demo

Run in another terminal:

```bash
make app
```

Open Streamlit, enter a sample customer profile, and show the prediction and retention recommendation.

## 9. Conclusion

Summarize that the project is a complete ML workflow: data → preprocessing → training → evaluation → deployment → report.
