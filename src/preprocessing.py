"""Preprocessing utilities for the Telco Customer Churn project.

The goal of this module is to keep all data cleaning and feature-preparation
logic reusable outside notebooks. The same code is used for model training,
API prediction, and future interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import  Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import TARGET_COL

ID_COL = "customerID"
POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"


@dataclass(frozen=True)
class FeatureSchema:
    """Container describing model input columns."""

    numeric_features: list[str]
    categorical_features: list[str]
    target_col: str = TARGET_COL
    id_col: str = ID_COL


def _strip_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from all object columns."""
    cleaned = df.copy()
    text_cols = [
        col
        for col in cleaned.columns
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col])
    ]
    for col in text_cols:
        cleaned[col] = cleaned[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        cleaned[col] = cleaned[col].replace("", np.nan)
    return cleaned


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco churn data without fitting any model-related transformer.

    Operations performed:
    - strip whitespace from text columns;
    - convert TotalCharges to numeric;
    - normalize empty TotalCharges values to NaN;
    - normalize target labels to Yes/No;
    - remove exact duplicate rows.

    This function does not impute missing values. Imputation belongs inside the
    scikit-learn pipeline to avoid data leakage.
    """
    cleaned = df.copy()
    cleaned = _strip_object_columns(cleaned)

    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(
            cleaned["TotalCharges"].replace({"": np.nan, " ": np.nan}),
            errors="coerce",
        )

    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = pd.to_numeric(cleaned["SeniorCitizen"], errors="coerce")

    if TARGET_COL in cleaned.columns:
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype("string").str.strip().str.lower()
        cleaned[TARGET_COL] = cleaned[TARGET_COL].map({
            "yes": POSITIVE_LABEL,
            "no": NEGATIVE_LABEL,
         }).fillna(cleaned[TARGET_COL])
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def encode_target(y: pd.Series) -> pd.Series:
    """Encode Churn target from Yes/No to 1/0."""
    mapping = {POSITIVE_LABEL: 1, NEGATIVE_LABEL: 0, 1: 1, 0: 0, "1": 1, "0": 0}
    encoded = y.map(mapping)
    if encoded.isna().any():
        bad_values = sorted(y[encoded.isna()].dropna().unique().tolist())
        raise ValueError(f"Unsupported target values found in {TARGET_COL}: {bad_values}")
    return encoded.astype(int)


def infer_feature_schema(df: pd.DataFrame, target_col: str = TARGET_COL, id_col: str = ID_COL) -> FeatureSchema:
    """Infer numeric and categorical feature columns from a cleaned DataFrame."""
    excluded = {target_col, id_col}
    feature_df = df.drop(columns=[c for c in excluded if c in df.columns])
    numeric_features = feature_df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [c for c in feature_df.columns if c not in numeric_features]
    return FeatureSchema(numeric_features=numeric_features, categorical_features=categorical_features)


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, Optional[pd.Series], FeatureSchema, pd.DataFrame]:
    """Return X, y, ids, feature schema, and cleaned dataframe.

    The returned X is still a pandas DataFrame. Encoding/scaling happens later
    inside the sklearn Pipeline.
    """
    cleaned = clean_telco_data(df)
    if TARGET_COL not in cleaned.columns:
        raise KeyError(f"Target column '{TARGET_COL}' not found in dataframe.")

    cleaned = cleaned.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    ids = cleaned[ID_COL].copy() if ID_COL in cleaned.columns else None
    y = encode_target(cleaned[TARGET_COL])
    schema = infer_feature_schema(cleaned)
    X = cleaned.drop(columns=[TARGET_COL] + ([ID_COL] if ID_COL in cleaned.columns else []))
    return X, y, ids, schema, cleaned


def make_one_hot_encoder() -> OneHotEncoder:
    """Create a OneHotEncoder compatible with several scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(schema: FeatureSchema) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_one_hot_encoder()),
        ]
    )

    transformers = []
    if schema.numeric_features:
        transformers.append(("numeric", numeric_pipeline, schema.numeric_features))
    if schema.categorical_features:
        transformers.append(("categorical", categorical_pipeline, schema.categorical_features))

    if not transformers:
        raise ValueError("No usable numeric or categorical features were found.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_model_pipeline(model, schema: FeatureSchema) -> Pipeline:
    """Build the final sklearn Pipeline: preprocessing + model."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(schema)),
            ("model", model),
        ]
    )


def get_feature_options(df: pd.DataFrame, schema: FeatureSchema, max_values: int = 50) -> dict[str, list]:
    """Collect categorical options for UI/API documentation."""
    options: dict[str, list] = {}
    for col in schema.categorical_features:
        values = df[col].dropna().astype(str).sort_values().unique().tolist()
        options[col] = values[:max_values]
    return options
