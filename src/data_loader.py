"""Data loading helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import RAW_DATA_PATH


def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV file as a pandas DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found at {path}")
    return pd.read_csv(path)

def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco customer churn dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run: python scripts/download_data.py"
        )
    return load_csv(path)

def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a basic quality report for each column."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": df.isna().mean().mul(100).round(2),
        "unique_count": df.nunique(dropna=False),
    })
