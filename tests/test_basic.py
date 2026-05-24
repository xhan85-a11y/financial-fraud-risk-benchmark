"""Basic tests for the research prototype."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from baseline import build_baseline_model
from data_generator import generate_synthetic_transactions
from preprocessing import make_train_test_data


def test_data_generator_has_expected_columns():
    df = generate_synthetic_transactions(n_samples=200, random_state=7)
    assert "is_fraud" in df.columns
    assert "transaction_amount" in df.columns
    assert len(df) == 200
    assert set(df["is_fraud"].unique()).issubset({0, 1})


def test_baseline_model_can_fit_and_predict():
    df = generate_synthetic_transactions(n_samples=400, random_state=11)
    x_train, x_test, y_train, _ = make_train_test_data(df)
    model = build_baseline_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    assert len(predictions) == len(x_test)
