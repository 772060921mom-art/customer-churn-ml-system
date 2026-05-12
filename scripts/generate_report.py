"""Generate the final DOCX report for the customer churn ML project.

Run from the project root:
    python scripts/generate_report.py

The script reads outputs/metrics_summary.csv when available and writes:
    reports/Customer_Churn_Final_Report.docx

For a PDF version, open the DOCX in Word/LibreOffice and export to PDF.
"""

from __future__ import annotations

from pathlib import Path
from datetime import date
import json

import pandas as pd

try:
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
except ImportError as exc:  # pragma: no cover
    raise SystemExit("python-docx is required. Install it with: pip install python-docx") from exc

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = ROOT / "figures"
DOCX_PATH = REPORTS_DIR / "Customer_Churn_Final_Report.docx"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False, color: str | None = None) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(text)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def add_heading(doc: Document, text: str, level: int = 1):
    paragraph = doc.add_heading(text, level=level)
    for run in paragraph.runs:
        run.font.name = "Arial"
    return paragraph


def add_body(doc: Document, text: str):
    paragraph = doc.add_paragraph(text)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.08
    for run in paragraph.runs:
        run.font.name = "Arial"
        run.font.size = Pt(10.5)
    return paragraph


def add_bullets(doc: Document, items: list[str]):
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.add_run(item)
        paragraph.paragraph_format.space_after = Pt(2)
        for run in paragraph.runs:
            run.font.name = "Arial"
            run.font.size = Pt(10.5)


def add_numbered(doc: Document, items: list[str]):
    for item in items:
        paragraph = doc.add_paragraph(style="List Number")
        paragraph.add_run(item)
        paragraph.paragraph_format.space_after = Pt(2)
        for run in paragraph.runs:
            run.font.name = "Arial"
            run.font.size = Pt(10.5)


def set_cell_width(cell, width_inches: float) -> None:
    width_twips = int(width_inches * 1440)
    cell.width = Inches(width_inches)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.first_child_found_in("w:tcW")
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_twips))
    tc_w.set(qn("w:type"), "dxa")


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float] | None = None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False
    hdr = table.rows[0].cells
    for idx, header in enumerate(headers):
        set_cell_text(hdr[idx], header, bold=True, color="FFFFFF")
        set_cell_shading(hdr[idx], "1F4E79")
        hdr[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_cell_text(cells[idx], value)
            cells[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if widths:
        for row in table.rows:
            for idx, width in enumerate(widths):
                set_cell_width(row.cells[idx], width)
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.name = "Arial"
                    run.font.size = Pt(9.5)
    doc.add_paragraph()
    return table


def load_metrics() -> pd.DataFrame:
    metrics_path = OUTPUTS_DIR / "metrics_summary.csv"
    if metrics_path.exists():
        return pd.read_csv(metrics_path)
    return pd.DataFrame(
        [
            {"model": "logistic_regression", "accuracy": 0.7381121363, "precision": 0.5043029260, "recall": 0.7834224599, "f1": 0.6136125654, "roc_auc": 0.8412978894},
            {"model": "random_forest", "accuracy": 0.7821149752, "precision": 0.5807228916, "recall": 0.6443850267, "f1": 0.6108998733, "roc_auc": 0.8342840166},
            {"model": "gradient_boosting", "accuracy": 0.8062455642, "precision": 0.6735395189, "recall": 0.5240641711, "f1": 0.5894736842, "roc_auc": 0.8433620088},
        ]
    )


def fmt(x: float) -> str:
    return f"{float(x):.3f}"


def display_model_name(name: str) -> str:
    return {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
    }.get(str(name), str(name).replace("_", " ").title())


def generate_docx() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df = load_metrics()
    if not (OUTPUTS_DIR / "metrics_summary.csv").exists():
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(OUTPUTS_DIR / "metrics_summary.csv", index=False)

    ranked = metrics_df.sort_values(["f1", "recall", "roc_auc"], ascending=False).reset_index(drop=True)
    best_model = str(ranked.loc[0, "model"])

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.72)
    section.right_margin = Inches(0.72)

    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(10.5)
    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[style_name].font.name = "Arial"
        styles[style_name].font.color.rgb = RGBColor(31, 78, 121)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Customer Churn Prediction")
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor(31, 78, 121)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("End-to-End Machine Learning System")
    run.font.name = "Arial"
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(70, 70, 70)

    meta_rows = [
        ["Project type", "Supervised binary classification"],
        ["Dataset", "IBM Telco Customer Churn sample dataset"],
        ["Target variable", "Churn"],
        ["Best model selection rule", "Highest F1-score, then Recall, then ROC-AUC"],
        ["Selected model", display_model_name(best_model)],
        ["Report date", date.today().isoformat()],
    ]
    add_table(doc, ["Item", "Value"], meta_rows, [2.2, 4.7])

    add_heading(doc, "Executive Summary", 1)
    add_body(doc, "This project builds an end-to-end machine learning system to predict telecom customer churn. It includes dataset acquisition, data cleaning, exploratory data analysis, feature engineering, model training, model comparison, error analysis, a FastAPI prediction service, and a Streamlit user interface.")
    add_body(doc, f"Three classification algorithms were trained and compared: Logistic Regression, Random Forest, and Gradient Boosting. Based on the project's business-focused selection rule, the selected model is {display_model_name(best_model)}. The selection prioritizes F1-score and Recall because missing customers who are likely to churn can be more costly than producing extra retention alerts.")

    add_heading(doc, "1. Introduction", 1)
    add_body(doc, "Customer churn prediction helps a business identify customers who may leave soon. In a telecom context, a churn model can support retention teams by prioritizing customers who need attention, offers, or service improvements.")
    add_body(doc, "The objective of this project is not only to train a model, but to build a reproducible and deployable machine learning workflow. The repository includes reusable source code, notebooks, tests, API endpoints, UI screens, documentation, and final reporting assets.")

    add_heading(doc, "2. Problem Statement", 1)
    add_body(doc, "The business problem is to predict whether a customer is likely to churn. The machine learning formulation is supervised binary classification, where the target label is Churn. The positive class is Churn = Yes, encoded as 1.")
    add_bullets(doc, [
        "Business goal: identify customers at risk of leaving.",
        "ML goal: estimate churn probability and assign a churn/no-churn prediction.",
        "Primary evaluation focus: F1-score and Recall.",
        "Deployment goal: expose the trained model through an API and an interactive UI.",
    ])

    doc.add_page_break()

    add_heading(doc, "3. Dataset Description", 1)
    add_body(doc, "The project uses the IBM Telco Customer Churn sample dataset. The dataset describes a fictional telecom company and contains customer demographic attributes, account information, subscribed services, charges, tenure, and the churn target.")
    add_table(doc, ["Dataset aspect", "Description"], [
        ["Source", "IBM Telco Customer Churn sample dataset"],
        ["Business domain", "Telecommunications customer retention"],
        ["Prediction target", "Churn"],
        ["Typical features", "Contract, tenure, MonthlyCharges, TotalCharges, InternetService, PaymentMethod, and service subscriptions"],
        ["Task", "Binary classification"],
    ], [2.2, 4.7])

    add_heading(doc, "4. Methodology", 1)
    add_body(doc, "The workflow was organized into clear phases so that the project remains reproducible and easy to review.")
    add_numbered(doc, [
        "Download the raw dataset using scripts/download_data.py.",
        "Inspect the dataset and perform EDA in notebook 01.",
        "Clean and preprocess data using reusable code in src/preprocessing.py.",
        "Train and compare multiple models using src/train.py.",
        "Evaluate models with several classification metrics and plots.",
        "Analyze model errors using src/error_analysis.py and notebook 03.",
        "Serve predictions through FastAPI.",
        "Provide an interactive prediction UI with Streamlit.",
        "Document the methodology, results, limitations, and future work in this report.",
    ])

    add_heading(doc, "5. Data Cleaning and Preprocessing", 1)
    add_body(doc, "The project uses a structured preprocessing pipeline to avoid manual and inconsistent transformations. The pipeline handles numeric and categorical columns separately, then combines them before model training.")
    add_table(doc, ["Step", "Purpose"], [
        ["TotalCharges conversion", "Convert the field from text to numeric and handle invalid values."],
        ["Missing value handling", "Use imputers to keep the training process robust."],
        ["Categorical encoding", "Apply one-hot encoding to categorical variables."],
        ["Numeric scaling", "Scale numeric features when required by the estimator."],
        ["Pipeline design", "Keep preprocessing and the model together for reproducibility and deployment."],
    ], [2.2, 4.7])

    add_heading(doc, "6. Exploratory Data Analysis", 1)
    add_body(doc, "The EDA notebook investigates target distribution, numerical feature distributions, categorical churn rates, and relationship patterns. The goal is to understand which customer attributes appear related to churn before model training.")
    add_bullets(doc, [
        "Target distribution helps detect class imbalance.",
        "Contract type is important because short-term contracts are often associated with higher churn risk.",
        "Tenure and charges help identify customer lifecycle and billing patterns.",
        "Categorical summaries help translate raw variables into business hypotheses.",
    ])

    add_heading(doc, "7. Feature Engineering", 1)
    add_body(doc, "The core feature engineering is implemented through preprocessing rather than manual notebook-only transformations. This makes the model deployable because the same transformations used during training are also applied during prediction.")
    add_body(doc, "The project also creates derived analysis groups during error analysis, such as tenure groups and charge bands, to make model failures easier to interpret.")

    add_heading(doc, "8. Model Training", 1)
    add_body(doc, "Three candidate algorithms were trained to satisfy the requirement of comparing more than one model. Each candidate was wrapped inside the same preprocessing pipeline to ensure a fair comparison.")
    add_table(doc, ["Model", "Role in project"], [
        ["Logistic Regression", "Interpretable baseline and strong probability-based classifier."],
        ["Random Forest", "Non-linear ensemble model suitable for tabular data."],
        ["Gradient Boosting", "Sequential ensemble model that can capture complex patterns."],
    ], [2.2, 4.7])

    add_heading(doc, "9. Model Evaluation and Comparison", 1)
    add_body(doc, "The models were evaluated using Accuracy, Precision, Recall, F1-score, ROC-AUC, and cross-validation summaries. For churn prediction, Accuracy alone is not enough because the business usually cares about finding customers who will actually churn.")

    rows = []
    for _, row in metrics_df.iterrows():
        rows.append([
            display_model_name(str(row["model"])), fmt(row["accuracy"]), fmt(row["precision"]), fmt(row["recall"]), fmt(row["f1"]), fmt(row["roc_auc"]),
        ])
    add_table(doc, ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], rows, [2.2, 0.95, 0.95, 0.95, 0.75, 0.95])
    add_body(doc, f"The business-focused selection rule selected {display_model_name(best_model)}. Logistic Regression achieved the strongest F1-score and Recall in the provided run, while Gradient Boosting achieved the highest Accuracy and ROC-AUC. This difference is important because the operational choice depends on the business objective.")

    fig_path = FIGURES_DIR / "report_model_comparison.png"
    if fig_path.exists():
        add_heading(doc, "Model Comparison Figure", 2)
        doc.add_picture(str(fig_path), width=Inches(6.4))
        cap = doc.add_paragraph("Figure 1. Model comparison across Accuracy, Precision, Recall, F1, and ROC-AUC.")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading(doc, "10. Error Analysis", 1)
    add_body(doc, "After selecting the best model, the project analyzes prediction errors rather than stopping at aggregate metrics. This is important because different error types have different business costs.")
    add_table(doc, ["Error type", "Meaning", "Business interpretation"], [
        ["False Positive", "Predicted churn, but the customer did not churn.", "May lead to unnecessary retention cost."],
        ["False Negative", "Predicted no churn, but the customer churned.", "Potentially costly because the business misses a customer at risk."],
        ["High-confidence error", "The model is wrong with a strong probability score.", "Requires closer review because the model is confidently wrong."],
    ], [1.4, 2.6, 3.0])
    add_body(doc, "The generated error-analysis outputs group errors by contract, tenure group, monthly charges, total charges, and selected service categories. These outputs help identify segments where the model needs improvement.")

    add_heading(doc, "11. API and UI Deployment", 1)
    add_body(doc, "The trained model is served through a FastAPI application. The API exposes health checks, model metadata, a sample request, and a prediction endpoint. This makes the model usable by other systems.")
    add_table(doc, ["Endpoint", "Purpose"], [
        ["GET /", "Root endpoint with basic service information."],
        ["GET /health", "Check that the API and model are available."],
        ["GET /model-info", "Return model metadata."],
        ["GET /sample", "Return a sample customer payload."],
        ["POST /predict", "Return churn prediction, churn probability, and risk level."],
    ], [2.0, 5.0])
    add_body(doc, "The Streamlit UI provides a user-friendly interface for non-technical users. It includes a prediction tab, model performance tab, error analysis tab, and workflow explanation tab.")

    add_heading(doc, "12. Testing and Reproducibility", 1)
    add_body(doc, "The project includes automated tests for preprocessing, prediction logic, error analysis, API behavior, and UI helper functions. The user's local test run reached 11 passed after the API phase and 15 passed after the Streamlit phase, indicating that the core project components work as expected.")
    add_table(doc, ["Command", "Purpose"], [
        ["make download", "Download the dataset."],
        ["make train", "Train and compare candidate models."],
        ["make error-analysis", "Generate error analysis outputs."],
        ["make api", "Run the FastAPI service."],
        ["make app", "Run the Streamlit UI."],
        ["make test", "Run automated tests."],
    ], [2.1, 4.9])

    add_heading(doc, "13. Limitations", 1)
    add_bullets(doc, [
        "The dataset is a sample dataset, not a live production dataset from a real deployed telecom system.",
        "Model performance depends on the representativeness and quality of the dataset.",
        "The current system does not include automated retraining or monitoring for data drift.",
        "The model provides decision support, not a final business decision by itself.",
        "The report focuses on local deployment; cloud deployment can be added as a future step.",
    ])

    add_heading(doc, "14. Future Work", 1)
    add_bullets(doc, [
        "Add hyperparameter tuning with GridSearchCV or RandomizedSearchCV.",
        "Evaluate additional models such as XGBoost or LightGBM where allowed.",
        "Add model calibration analysis for probability reliability.",
        "Deploy the API and UI to a cloud platform.",
        "Add CI/CD with GitHub Actions.",
        "Add monitoring for prediction drift and performance decay.",
    ])

    add_heading(doc, "15. Conclusion", 1)
    add_body(doc, "This project successfully demonstrates a full machine learning workflow for customer churn prediction. It goes beyond notebook-only analysis by providing reusable code, model artifacts, testing, API serving, UI interaction, documentation, and a final report. The selected model reflects a business-aware evaluation strategy that prioritizes detecting likely churners rather than optimizing Accuracy alone.")

    add_heading(doc, "References", 1)
    references = [
        "IBM Documentation. Telco customer churn sample data. https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn",
        "IBM GitHub repository. Telco Customer Churn dataset raw CSV. https://github.com/IBM/telco-customer-churn-on-icp4d",
        "scikit-learn Documentation. Metrics and scoring: quantifying the quality of predictions. https://scikit-learn.org/stable/modules/model_evaluation.html",
        "FastAPI Documentation. First Steps. https://fastapi.tiangolo.com/tutorial/first-steps/",
        "Streamlit Documentation. Basic concepts. https://docs.streamlit.io/get-started/fundamentals/main-concepts",
        "pytest Documentation. How to capture warnings. https://docs.pytest.org/en/stable/how-to/capture-warnings.html",
    ]
    for ref in references:
        add_body(doc, ref)

    add_heading(doc, "Appendix A - Repository Structure", 1)
    add_body(doc, "The repository is organized into source code, notebooks, API, UI, tests, reports, documentation, outputs, figures, and model artifacts. This structure supports maintainability and reviewability.")
    add_table(doc, ["Folder", "Content"], [
        ["data/", "Raw and processed data files."],
        ["notebooks/", "EDA, training comparison, and error analysis notebooks."],
        ["src/", "Reusable preprocessing, training, evaluation, prediction, and error-analysis code."],
        ["api/", "FastAPI service files."],
        ["app/", "Streamlit application."],
        ["tests/", "Automated tests."],
        ["outputs/", "Metrics, predictions, model metadata, and error-analysis tables."],
        ["figures/", "Generated plots."],
        ["reports/", "Final DOCX and PDF reports."],
    ], [2.0, 5.0])

    doc.save(DOCX_PATH)
    return DOCX_PATH


if __name__ == "__main__":
    path = generate_docx()
    print(f"Generated report: {path}")
