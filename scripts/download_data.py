"""Download the IBM Telco Customer Churn dataset.

Run from the project root:
    python scripts/download_data.py
"""

from pathlib import Path
import requests

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
OUTPUT_PATH = Path("data/raw/Telco-Customer-Churn.csv")


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    OUTPUT_PATH.write_bytes(response.content)
    print(f"Downloaded dataset to {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
