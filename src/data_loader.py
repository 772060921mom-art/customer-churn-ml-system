"""Data loading helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import RAW_DATA_PATH


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco customer churn dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run: python scripts/download_data.py")
    return pd.read_csv(path)
