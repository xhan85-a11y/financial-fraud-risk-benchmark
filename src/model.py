"""Improved lightweight model for fraud-risk classification."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from preprocessing import wrap_with_preprocessor


def build_improved_model(random_state: int = 42):
    """Create a random-forest model for non-linear risk patterns.

    The model remains lightweight enough for laptop execution while capturing
    interactions such as high amount + device mismatch + supplier risk.
    """
    estimator = RandomForestClassifier(
        n_estimators=180,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    return wrap_with_preprocessor(estimator)
