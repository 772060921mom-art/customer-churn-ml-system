"""Streamlit UI for the Customer Churn Prediction project.

Run from the project root after training the model:
    streamlit run app/streamlit_app.py

or:
    make app
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Streamlit executes this file with app/ as the first import path.
# Add the project root so imports like `from src...` work on Windows, macOS, and Linux.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from api.schemas import CustomerInput
from src.config import FIGURES_DIR, MODELS_DIR, OUTPUTS_DIR
from src.predict import load_best_model, predict_one
from src.ui_helpers import build_customer_payload, get_retention_recommendation

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = OUTPUTS_DIR / "best_model_metadata.json"
METRICS_PATH = OUTPUTS_DIR / "metrics_summary.csv"

YES_NO = ["Yes", "No"]
YES_NO_REVERSED = ["No", "Yes"]
NO_YES_NO_PHONE = ["No", "Yes", "No phone service"]
NO_YES_NO_INTERNET = ["No", "Yes", "No internet service"]


@st.cache_resource(show_spinner=False)
def cached_model():
    """Load the saved sklearn pipeline once per Streamlit session."""
    return load_best_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_json_file(path: str) -> dict[str, Any]:
    """Load a JSON file if it exists."""
    json_path = Path(path)
    if not json_path.exists():
        return {}
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_metrics(path: str) -> pd.DataFrame:
    """Load model comparison metrics if available."""
    csv_path = Path(path)
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def show_project_status(metadata: dict[str, Any]) -> None:
    """Render model/project status in the sidebar."""
    st.sidebar.header("Project Status")
    if MODEL_PATH.exists():
        st.sidebar.success("Model artifact found")
    else:
        st.sidebar.error("Model artifact missing")
        st.sidebar.code("make train", language="bash")

    st.sidebar.write(f"Model path: `{MODEL_PATH}`")
    st.sidebar.write(f"Best model: `{metadata.get('best_model', 'unknown')}`")
    st.sidebar.write(f"Version: `{metadata.get('model_version', 'unknown')}`")
    st.sidebar.divider()
    st.sidebar.caption("Run order: make download → make train → make error-analysis → make app")


def render_prediction_form() -> None:
    """Render the customer input widgets and prediction result.

    The widgets are intentionally rendered outside ``st.form`` so dependent
    choices can update immediately when a user changes Phone Service or
    Internet Service. A Streamlit form delays reruns until submit, which makes
    dynamic option filtering feel broken.
    """
    st.subheader("Predict customer churn risk")
    st.write(
        "Enter a customer's profile. The app will load the trained `best_model.joblib` "
        "pipeline and return a churn probability plus a simple risk level."
    )
    st.caption(
        "The available choices update automatically. For example, a customer with no "
        "phone service cannot select multiple phone lines, and a customer with no "
        "internet service cannot select internet add-ons."
    )

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        customer_id = st.text_input("Customer ID", value="sample-ui-001")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], help="0 = No, 1 = Yes")
        partner = st.selectbox("Partner", YES_NO)
        dependents = st.selectbox("Dependents", YES_NO_REVERSED)
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)

    with col_b:
        phone_service = st.selectbox("Phone Service", YES_NO)

        multiple_line_options = ["No phone service"] if phone_service == "No" else ["No", "Yes"]
        multiple_lines = st.selectbox(
            "Multiple Lines",
            multiple_line_options,
            disabled=len(multiple_line_options) == 1,
            help=(
                "Fixed to 'No phone service' because Phone Service is 'No'."
                if phone_service == "No"
                else "Available because Phone Service is 'Yes'."
            ),
        )

        internet_options = ["DSL", "Fiber optic"] if phone_service == "No" else ["DSL", "Fiber optic", "No"]
        internet_default_index = 1 if "Fiber optic" in internet_options else 0
        internet_service = st.selectbox(
            "Internet Service",
            internet_options,
            index=internet_default_index,
            help=(
                "At least one core service is required, so 'No' is hidden when Phone Service is 'No'."
                if phone_service == "No"
                else "Choose 'No' only when the customer has phone service but no internet service."
            ),
        )

        internet_addon_options = ["No internet service"] if internet_service == "No" else ["No", "Yes"]
        internet_addon_disabled = len(internet_addon_options) == 1
        addon_help = (
            "Fixed to 'No internet service' because Internet Service is 'No'."
            if internet_service == "No"
            else "Available because the customer has internet service."
        )

        online_security = st.selectbox(
            "Online Security",
            internet_addon_options,
            disabled=internet_addon_disabled,
            help=addon_help,
        )
        online_backup = st.selectbox(
            "Online Backup",
            internet_addon_options,
            index=min(1, len(internet_addon_options) - 1),
            disabled=internet_addon_disabled,
            help=addon_help,
        )
        device_protection = st.selectbox(
            "Device Protection",
            internet_addon_options,
            disabled=internet_addon_disabled,
            help=addon_help,
        )

    with col_c:
        tech_support = st.selectbox(
            "Tech Support",
            internet_addon_options,
            disabled=internet_addon_disabled,
            help=addon_help,
        )
        streaming_tv = st.selectbox(
            "Streaming TV",
            internet_addon_options,
            index=min(1, len(internet_addon_options) - 1),
            disabled=internet_addon_disabled,
            help=addon_help,
        )
        streaming_movies = st.selectbox(
            "Streaming Movies",
            internet_addon_options,
            index=min(1, len(internet_addon_options) - 1),
            disabled=internet_addon_disabled,
            help=addon_help,
        )
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", YES_NO)
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    charge_a, charge_b = st.columns(2)
    with charge_a:
        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.01,
            value=85.50,
            step=1.0,
            help="Monthly charges must be greater than zero for an active customer profile.",
        )

    with charge_b:
        auto_total = tenure * monthly_charges
        if tenure == 0:
            total_charges = 0.0
            st.info("Total Charges is fixed at 0.00 when Tenure is 0 months.")
        else:
            use_auto_total = st.checkbox("Estimate Total Charges automatically", value=True)
            total_charges = None
            if not use_auto_total:
                total_charges = st.number_input(
                    "Total Charges",
                    min_value=0.01,
                    value=float(max(auto_total, 0.01)),
                    step=10.0,
                    help="For customers with tenure greater than 0, Total Charges must be greater than 0.",
                )
            else:
                st.info(f"Estimated Total Charges: {auto_total:,.2f}")

    submitted = st.button("Predict Churn", type="primary")

    if not submitted:
        return

    if not MODEL_PATH.exists():
        st.error("Model not found. Train the model first using `make train`.")
        return

    payload = build_customer_payload(
        customer_id=customer_id,
        gender=gender,
        senior_citizen=senior_citizen,
        partner=partner,
        dependents=dependents,
        tenure=tenure,
        phone_service=phone_service,
        multiple_lines=multiple_lines,
        internet_service=internet_service,
        online_security=online_security,
        online_backup=online_backup,
        device_protection=device_protection,
        tech_support=tech_support,
        streaming_tv=streaming_tv,
        streaming_movies=streaming_movies,
        contract=contract,
        paperless_billing=paperless_billing,
        payment_method=payment_method,
        monthly_charges=monthly_charges,
        total_charges=total_charges,
    )

    try:
        validated_payload = CustomerInput.model_validate(payload)
    except ValidationError as exc:
        st.error("Invalid customer profile. Please fix the inconsistent inputs before prediction.")
        with st.expander("Validation details"):
            st.json(exc.errors())
        with st.expander("Submitted payload"):
            st.json(payload)
        st.stop()

    features = validated_payload.model_dump(exclude={"customerID"})

    try:
        model = cached_model()
        result = predict_one(features, model=model)
    except Exception as exc:
        st.exception(exc)
        st.stop()

    probability = float(result["churn_probability"])
    prediction = result["prediction"]
    risk_level = result["risk_level"]

    st.divider()
    st.subheader("Prediction result")

    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Prediction", prediction)
    metric_b.metric("Churn Probability", f"{probability:.1%}")
    metric_c.metric("Risk Level", risk_level)

    st.progress(min(max(probability, 0.0), 1.0))
    st.write("**Recommended action:**", get_retention_recommendation(probability))

    with st.expander("Show validated request payload"):
        st.json(validated_payload.model_dump())


def render_model_performance(metadata: dict[str, Any]) -> None:
    """Render metrics and saved evaluation figures."""
    st.subheader("Model performance")
    metrics_df = load_metrics(str(METRICS_PATH))

    if metrics_df.empty:
        st.warning("Metrics not found. Run `make train` first.")
    else:
        st.dataframe(metrics_df, use_container_width=True)
        st.caption("Best model is selected by F1-score, then Recall, then ROC-AUC.")

    model_comparison = FIGURES_DIR / "model_comparison.png"
    confusion_matrix = FIGURES_DIR / "confusion_matrix_best_model.png"
    roc_curve = FIGURES_DIR / "roc_curve.png"
    pr_curve = FIGURES_DIR / "precision_recall_curve.png"

    figure_paths = [model_comparison, confusion_matrix, roc_curve, pr_curve]
    available_figures = [path for path in figure_paths if path.exists()]
    if available_figures:
        for path in available_figures:
            st.image(str(path), caption=path.name, use_container_width=True)
    else:
        st.info("Evaluation figures will appear here after running `make train`.")

    if metadata:
        with st.expander("Best model metadata"):
            st.json(metadata)


def render_error_analysis() -> None:
    """Render saved error-analysis outputs if they exist."""
    st.subheader("Error analysis summary")
    summary_path = OUTPUTS_DIR / "error_summary.json"
    error_csv_path = OUTPUTS_DIR / "error_analysis.csv"

    if not summary_path.exists() or not error_csv_path.exists():
        st.warning("Error-analysis outputs not found. Run `make error-analysis` first.")
        return

    summary = load_json_file(str(summary_path))
    st.json(summary)

    error_df = pd.read_csv(error_csv_path)
    st.write("Sample of prediction outcomes and error labels:")
    st.dataframe(error_df.head(25), use_container_width=True)

    for filename in [
        "error_type_distribution.png",
        "probability_distribution_by_error_type.png",
        "error_rate_by_contract.png",
        "false_negative_rate_by_contract.png",
        "error_rate_by_tenure_group.png",
    ]:
        path = FIGURES_DIR / filename
        if path.exists():
            st.image(str(path), caption=filename, use_container_width=True)


def render_how_it_works() -> None:
    """Explain the workflow for reviewers and users."""
    st.subheader("How this app works")
    st.markdown(
        """
        1. The project downloads the Telco Customer Churn dataset.
        2. The training script cleans the data and builds a scikit-learn Pipeline.
        3. Three models are trained and compared: Logistic Regression, Random Forest, and Gradient Boosting.
        4. The best model is saved as `models/best_model.joblib`.
        5. This Streamlit app loads that saved model and predicts churn risk for one customer at a time.

        The app does not retrain the model. It only performs inference using the saved production artifact.
        """
    )
    st.code(
        "make download\nmake train\nmake error-analysis\nmake api\nmake app",
        language="bash",
    )


def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(
        page_title="Customer Churn Prediction",
        page_icon="📉",
        layout="wide",
    )

    metadata = load_json_file(str(METADATA_PATH))
    show_project_status(metadata)

    st.title("Customer Churn Prediction")
    st.caption("End-to-end machine learning system: data → model → API → UI")

    tab_predict, tab_performance, tab_errors, tab_explain = st.tabs(
        ["Predict", "Model Performance", "Error Analysis", "How It Works"]
    )

    with tab_predict:
        render_prediction_form()
    with tab_performance:
        render_model_performance(metadata)
    with tab_errors:
        render_error_analysis()
    with tab_explain:
        render_how_it_works()


if __name__ == "__main__":
    main()
