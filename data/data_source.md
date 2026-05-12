# Data Source

## Dataset Name

IBM Telco Customer Churn Dataset

## Source

- Official IBM documentation describes the Telco Customer Churn sample as data for a fictional telecommunications company. The `Churn` column indicates whether the customer departed within the last month.
- A raw CSV copy is available from IBM's public GitHub repository used in the download script.

## Local Path

```text
data/raw/Telco-Customer-Churn.csv
```

## Target Variable

```text
Churn
```

Values:

- `Yes`: customer churned.
- `No`: customer did not churn.

## Expected Columns

Typical columns include:

- `customerID`
- `gender`
- `SeniorCitizen`
- `Partner`
- `Dependents`
- `tenure`
- `PhoneService`
- `MultipleLines`
- `InternetService`
- `OnlineSecurity`
- `OnlineBackup`
- `DeviceProtection`
- `TechSupport`
- `StreamingTV`
- `StreamingMovies`
- `Contract`
- `PaperlessBilling`
- `PaymentMethod`
- `MonthlyCharges`
- `TotalCharges`
- `Churn`

## Notes

This dataset is suitable for a supervised binary classification project. It is commonly used to demonstrate churn prediction workflows, preprocessing, model comparison, and business-focused evaluation.
