# Model Training Guide

This project trains and compares three supervised binary classification models for customer churn prediction:

1. Logistic Regression
2. Random Forest Classifier
3. Gradient Boosting Classifier

## Run Training

From the project root:

```bash
python scripts/download_data.py
python -m src.train
```

## Generated Artifacts

```text
models/logistic_regression.joblib
models/random_forest.joblib
models/gradient_boosting.joblib
models/best_model.joblib
outputs/metrics_summary.csv
outputs/classification_reports.json
outputs/predictions_test.csv
outputs/best_model_metadata.json
figures/model_comparison.png
figures/confusion_matrix_best_model.png
figures/roc_curve.png
figures/precision_recall_curve.png
```

## Model Selection Rule

The best model is selected using:

1. Highest F1-score
2. Highest Recall if F1 is tied
3. Highest ROC-AUC if Recall is tied

This rule is used because churn prediction should balance identifying actual churners with avoiding excessive false alarms.
