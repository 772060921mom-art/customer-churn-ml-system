"""Verify that the repository contains the expected final-project files.

This script is intentionally lightweight. It checks project structure and common
outputs without requiring the model to be retrained.

Run from project root:
    python scripts/verify_project.py
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATHS = [
    "README.md",
    "requirements.txt",
    "Makefile",
    "LICENSE",
    "src/preprocessing.py",
    "src/train.py",
    "src/evaluate.py",
    "src/error_analysis.py",
    "src/predict.py",
    "api/main.py",
    "api/schemas.py",
    "app/streamlit_app.py",
    "scripts/download_data.py",
    "scripts/generate_report.py",
    "notebooks/01_data_understanding_eda.ipynb",
    "notebooks/02_model_training_comparison.ipynb",
    "notebooks/03_error_analysis.ipynb",
    "tests/test_preprocessing.py",
    "tests/test_prediction.py",
    "tests/test_api.py",
    "tests/test_error_analysis.py",
    "tests/test_ui_helpers.py",
    "reports/Customer_Churn_Final_Report.docx",
    "reports/Customer_Churn_Final_Report.pdf",
    "docs/submission_checklist.md",
    "docs/reproducibility.md",
    "cards/data_card.md",
    "cards/model_card.md",
]

OPTIONAL_GENERATED_PATHS = [
    "data/raw/Telco-Customer-Churn.csv",
    "models/best_model.joblib",
    "outputs/metrics_summary.csv",
    "outputs/predictions_test.csv",
    "outputs/error_summary.json",
    "figures/model_comparison.png",
]


def check_paths(paths: list[str]) -> list[str]:
    """Return paths that do not exist."""
    return [path for path in paths if not (PROJECT_ROOT / path).exists()]


def main() -> None:
    missing_required = check_paths(REQUIRED_PATHS)
    missing_optional = check_paths(OPTIONAL_GENERATED_PATHS)

    print("Project verification")
    print("=" * 60)

    if missing_required:
        print("Missing required files:")
        for path in missing_required:
            print(f"  - {path}")
        raise SystemExit(1)

    print("Required files: OK")

    if missing_optional:
        print("Optional generated files not found yet:")
        for path in missing_optional:
            print(f"  - {path}")
        print("Run: make download && make train && make error-analysis")
    else:
        print("Generated artifacts: OK")

    print("Verification completed.")


if __name__ == "__main__":
    main()
