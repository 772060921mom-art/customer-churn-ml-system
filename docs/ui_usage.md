# Streamlit UI Usage Guide

This project includes a Streamlit interface for non-technical users who want to test churn prediction without calling the API manually.

## Prerequisites

Run these commands from the project root:

```bash
make install
make download
make train
make error-analysis
```

The app needs the saved model file:

```text
models/best_model.joblib
```

It can also display metrics and error-analysis figures when these files are available:

```text
outputs/metrics_summary.csv
outputs/error_summary.json
figures/*.png
```

## Run the UI

```bash
make app
```

Manual equivalent:

```bash
streamlit run app/streamlit_app.py
```

Then open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

## UI Pages

### Predict

A customer input form. It returns:

- Prediction: `Churn` or `No Churn`
- Churn probability
- Risk level: `Low`, `Medium`, or `High`
- A practical retention recommendation

### Model Performance

Displays model comparison metrics and saved evaluation figures.

### Error Analysis

Displays false positive / false negative summaries and saved error-analysis plots.

### How It Works

Explains the end-to-end workflow for reviewers.

## Important Note

The Streamlit app does not train the model. It only loads the saved model artifact created by:

```bash
make train
```


## Troubleshooting: `ModuleNotFoundError: No module named 'src'`

Run Streamlit from the project root:

```bash
streamlit run app/streamlit_app.py
```

The app also adds the project root to `sys.path` at runtime so the `src` package can be imported reliably.
