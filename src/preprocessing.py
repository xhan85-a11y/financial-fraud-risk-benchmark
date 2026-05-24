"""Preprocessing utilities for the fraud-risk benchmark."""
from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "is_fraud"
ID_COLUMNS = ["transaction_id", "fraud_probability"]
CATEGORICAL_COLUMNS = ["customer_segment", "payment_channel"]
NUMERIC_COLUMNS = [
    "transaction_amount",
    "account_age_days",
    "prior_disputes",
    "prior_chargebacks",
    "supplier_risk_score",
    "cross_border",
    "high_velocity_flag",
    "night_transaction",
    "device_mismatch",
]


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into model features and target labels."""
    x = df.drop(columns=[TARGET] + [col for col in ID_COLUMNS if col in df.columns])
    y = df[TARGET].astype(int)
    return x, y


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing steps for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )


def make_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
):
    """Return train/test splits for model evaluation."""
    x, y = split_features_target(df)
    return train_test_split(x, y, test_size=test_size, stratify=y, random_state=random_state)


def wrap_with_preprocessor(estimator) -> Pipeline:
    """Build a scikit-learn Pipeline using the shared preprocessing logic."""
    return Pipeline([("preprocessor", build_preprocessor()), ("classifier", estimator)])
