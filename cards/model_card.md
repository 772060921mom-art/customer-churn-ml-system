# Model Card — Customer Churn Prediction

## Model Purpose

This model predicts whether a telecom customer is likely to churn.

## Problem Type

- Supervised learning
- Binary classification
- Positive class: `Churn = Yes`

## Candidate Models

1. Logistic Regression
2. Random Forest Classifier
3. Gradient Boosting Classifier

## Model Selection Rule

The final model is selected using:

1. highest F1-score;
2. highest Recall if F1-score is tied;
3. highest ROC-AUC if Recall is tied.

## Training Pipeline

The model uses a scikit-learn Pipeline:

- Numeric features: median imputation + standard scaling
- Categorical features: most-frequent imputation + one-hot encoding
- Estimator: selected best classifier

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Cross-validation metrics

## Intended Use

The model is intended for educational and decision-support purposes, such as ranking customers by churn risk for retention analysis.

## Not Intended Use

The model should not be used as the only basis for high-impact customer decisions without additional business review and monitoring.

## Limitations

- The dataset is a sample dataset and may not represent a real company's current customer base.
- Churn patterns may change over time.
- The model should be monitored and retrained if deployed in a real environment.

## Artifacts

Generated after training:

```text
models/best_model.joblib
outputs/metrics_summary.csv
outputs/best_model_metadata.json
outputs/predictions_test.csv
figures/confusion_matrix_best_model.png
figures/roc_curve.png
figures/precision_recall_curve.png
```
