# Error Analysis Guide

This guide explains Phase 3 of the project: analyzing model mistakes after model training and selection.

## Purpose

Model evaluation metrics tell us **how well the model performs overall**. Error analysis tells us **where and why the model fails**.

For customer churn prediction, error analysis is especially important because different errors have different business costs:

| Error Type | Meaning | Business Impact |
|---|---|---|
| True Positive (TP) | Customer churned and model predicted churn | Correct retention target |
| True Negative (TN) | Customer did not churn and model predicted no churn | Correctly ignored |
| False Positive (FP) | Customer did not churn but model predicted churn | Wasted retention effort |
| False Negative (FN) | Customer churned but model predicted no churn | Missed churn risk |

In this project, **False Negatives** are usually the most important error type because the business misses a customer who actually churns.

## Prerequisites

Run training first:

```bash
python scripts/download_data.py
python -m src.train
```

Training creates:

```text
outputs/predictions_test.csv
models/best_model.joblib
```

Then run error analysis:

```bash
python -m src.error_analysis
```

or:

```bash
make error-analysis
```

## Generated Outputs

```text
outputs/error_analysis.csv
outputs/error_summary.json
outputs/high_confidence_errors.csv
outputs/error_by_contract.csv
outputs/error_by_internetservice.csv
outputs/error_by_paymentmethod.csv
outputs/error_by_tenure_group.csv
outputs/error_by_monthly_charges_group.csv
outputs/error_by_total_charges_group.csv
```

## Generated Figures

```text
figures/error_type_distribution.png
figures/probability_distribution_by_error_type.png
figures/error_rate_by_contract.png
figures/false_negative_rate_by_contract.png
figures/error_rate_by_tenure_group.png
```

## How to Interpret Outputs

### 1. `error_summary.json`

This file contains the main error KPIs:

- total test records;
- total errors;
- overall error rate;
- false positives;
- false negatives;
- false negative rate among actual churners;
- false positive rate among actual non-churners;
- average confidence for wrong predictions.

### 2. `high_confidence_errors.csv`

This file contains cases where the model was wrong but confident.

These cases are useful because they may reveal:

- missing predictive features;
- confusing customer patterns;
- possible label noise;
- cases where the selected classification threshold is not ideal.

### 3. Segment-level error files

Files like `error_by_contract.csv` and `error_by_tenure_group.csv` show whether the model fails more often for specific customer groups.

Key columns:

| Column | Meaning |
|---|---|
| `records` | number of customers in the segment |
| `actual_churners` | actual churners in the segment |
| `predicted_churners` | predicted churners in the segment |
| `errors` | total wrong predictions |
| `FP` | false positives |
| `FN` | false negatives |
| `error_rate` | errors / records |
| `false_negative_rate` | FN / actual churners |
| `false_positive_rate` | FP / actual non-churners |

## Report-Ready Interpretation Template

Use the following paragraph structure in the final report:

1. The selected model achieved the best balance based on the project selection rule.
2. Error analysis shows how many predictions were TP, TN, FP, and FN.
3. False Negatives are the most business-critical errors because they represent customers who churned but were not flagged by the model.
4. Segment-level analysis shows whether the model performs worse for specific customer groups, such as contract type or tenure group.
5. High-confidence mistakes suggest cases where the model is strongly wrong and should be inspected manually.
6. Future improvements may include threshold tuning, probability calibration, additional customer behavior features, or more advanced models.

## Recommended Next Step

After Phase 3, the next production phase is:

```text
Phase 4 — FastAPI Prediction Service
```

The API should load `models/best_model.joblib` and expose a `/predict` endpoint for customer churn prediction.
