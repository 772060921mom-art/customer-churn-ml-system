"""Download the IBM Telco Customer Churn dataset.

Run from the project root:
    python scripts/download_data.py
"""

from pathlib import Path

import requests


DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def download_dataset(url: str = DATA_URL, output_path: Path = OUTPUT_PATH) -> Path:
    """Download the raw dataset and return the saved file path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    output_path.write_bytes(response.content)
    return output_path


def main() -> None:
    saved_path = download_dataset()
    print(f"Downloaded dataset to {saved_path.resolve()}")


if __name__ == "__main__":
    main()