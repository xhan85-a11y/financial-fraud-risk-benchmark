"""Baseline model for transaction fraud-risk classification."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression

from preprocessing import wrap_with_preprocessor


def build_baseline_model(random_state: int = 42):
    """Create a transparent logistic-regression baseline.

    Logistic regression is used as a simple benchmark because it is fast,
    interpretable, and common in risk-scoring workflows.
    """
    estimator = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )
    return wrap_with_preprocessor(estimator)
