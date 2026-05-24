"""Synthetic financial transaction data generator.

The generator creates a small tabular dataset for a narrow fraud-risk
classification task. It is not intended to represent any real institution.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


DEFAULT_OUTPUT = Path("outputs/synthetic_transactions.csv")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate_synthetic_transactions(
    n_samples: int = 5000,
    random_state: int = 42,
    output_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Generate synthetic transactions with a fraud-risk label.

    Parameters
    ----------
    n_samples:
        Number of rows to generate.
    random_state:
        Seed for reproducibility.
    output_path:
        Optional CSV output path. When provided, the dataset is saved.

    Returns
    -------
    pandas.DataFrame
        Synthetic transaction-level data with target column ``is_fraud``.
    """
    rng = np.random.default_rng(random_state)

    transaction_amount = rng.lognormal(mean=3.2, sigma=0.9, size=n_samples)
    account_age_days = rng.integers(5, 3650, size=n_samples)
    prior_disputes = rng.poisson(lam=0.25, size=n_samples)
    prior_chargebacks = rng.poisson(lam=0.12, size=n_samples)
    supplier_risk_score = rng.beta(a=2.0, b=6.0, size=n_samples)
    cross_border = rng.binomial(1, 0.18, size=n_samples)
    high_velocity_flag = rng.binomial(1, 0.12, size=n_samples)
    night_transaction = rng.binomial(1, 0.22, size=n_samples)
    device_mismatch = rng.binomial(1, 0.10, size=n_samples)
    customer_segment = rng.choice(["retail", "small_business", "enterprise"], n_samples, p=[0.62, 0.28, 0.10])
    payment_channel = rng.choice(["card", "bank_transfer", "wallet"], n_samples, p=[0.56, 0.27, 0.17])

    segment_risk = np.select(
        [customer_segment == "retail", customer_segment == "small_business", customer_segment == "enterprise"],
        [0.25, 0.45, 0.15],
    )
    channel_risk = np.select(
        [payment_channel == "card", payment_channel == "bank_transfer", payment_channel == "wallet"],
        [0.35, 0.15, 0.50],
    )

    log_amount = np.log1p(transaction_amount)
    logit = (
        -5.0
        + 0.55 * (log_amount - log_amount.mean())
        - 0.00035 * account_age_days
        + 0.75 * prior_disputes
        + 1.05 * prior_chargebacks
        + 2.3 * supplier_risk_score
        + 0.85 * cross_border
        + 1.35 * high_velocity_flag
        + 0.55 * night_transaction
        + 1.15 * device_mismatch
        + segment_risk
        + channel_risk
        + rng.normal(0, 0.45, n_samples)
    )
    fraud_probability = _sigmoid(logit)
    is_fraud = rng.binomial(1, fraud_probability)

    df = pd.DataFrame(
        {
            "transaction_id": [f"txn_{i:06d}" for i in range(n_samples)],
            "transaction_amount": transaction_amount.round(2),
            "account_age_days": account_age_days,
            "prior_disputes": prior_disputes,
            "prior_chargebacks": prior_chargebacks,
            "supplier_risk_score": supplier_risk_score.round(4),
            "cross_border": cross_border,
            "high_velocity_flag": high_velocity_flag,
            "night_transaction": night_transaction,
            "device_mismatch": device_mismatch,
            "customer_segment": customer_segment,
            "payment_channel": payment_channel,
            "fraud_probability": fraud_probability.round(4),
            "is_fraud": is_fraud,
        }
    )

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    return df


if __name__ == "__main__":
    data = generate_synthetic_transactions(output_path=DEFAULT_OUTPUT)
    print(f"Generated {len(data)} rows at {DEFAULT_OUTPUT}")
