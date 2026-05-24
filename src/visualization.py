"""Visualization helpers for model comparison outputs."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def plot_model_curves(models: Dict[str, object], x_test, y_test, output_dir: str | Path) -> None:
    """Save ROC and precision-recall comparison plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, x_test, y_test, name=name, ax=ax)
    ax.set_title("ROC curve comparison")
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in models.items():
        PrecisionRecallDisplay.from_estimator(model, x_test, y_test, name=name, ax=ax)
    ax.set_title("Precision-recall curve comparison")
    fig.tight_layout()
    fig.savefig(out / "precision_recall_curve.png", dpi=150)
    plt.close(fig)


def save_feature_importance(model, output_path: str | Path, top_n: int = 12) -> pd.DataFrame:
    """Save feature importances for tree-based models when available."""
    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]
    if not hasattr(classifier, "feature_importances_"):
        return pd.DataFrame()

    feature_names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame(
        {"feature": feature_names, "importance": classifier.feature_importances_}
    ).sort_values("importance", ascending=False)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(path.with_suffix(".csv"), index=False)

    top = importance.head(top_n).sort_values("importance")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance"])
    ax.set_title("Top random-forest feature importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return importance
