"""Run the full reproducible experiment.

Usage:
    python experiments/run_experiment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from baseline import build_baseline_model
from data_generator import generate_synthetic_transactions
from evaluation import evaluate_classifier, save_metrics
from model import build_improved_model
from preprocessing import make_train_test_data
from visualization import plot_model_curves, save_feature_importance


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_synthetic_transactions(
        n_samples=5000,
        random_state=42,
        output_path=output_dir / "synthetic_transactions.csv",
    )
    x_train, x_test, y_train, y_test = make_train_test_data(df, test_size=0.25, random_state=42)

    models = {
        "baseline_logistic_regression": build_baseline_model(random_state=42),
        "improved_random_forest": build_improved_model(random_state=42),
    }

    metrics = {}
    for name, estimator in models.items():
        estimator.fit(x_train, y_train)
        metrics[name] = evaluate_classifier(estimator, x_test, y_test)

    save_metrics(metrics, output_dir / "metrics.json")
    plot_model_curves(models, x_test, y_test, output_dir)
    save_feature_importance(models["improved_random_forest"], output_dir / "feature_importance")

    summary = pd.DataFrame(metrics).T[
        ["roc_auc", "average_precision", "precision", "recall", "f1", "positive_rate"]
    ]
    print("\nModel comparison")
    print(summary.round(4).to_string())
    print(f"\nOutputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
