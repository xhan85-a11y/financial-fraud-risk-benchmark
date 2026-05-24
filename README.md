# Financial Fraud Risk Benchmark

A lightweight research prototype for comparing a transparent baseline model with a non-linear machine-learning model on synthetic financial transaction fraud-risk data.

## Project overview

This repository implements a small, reproducible fraud-risk classification workflow. It generates synthetic financial transaction data, trains two models, evaluates them with classification metrics, and saves visual outputs.

The project is intentionally narrow. It focuses on one research question rather than trying to build a broad financial fraud platform.

## Research problem

Can a lightweight non-linear model improve transaction-level fraud-risk classification compared with a transparent logistic-regression baseline on synthetic financial transaction data?

## Why the topic matters

Fraud-risk detection is a common problem in financial analytics, accounting transparency, and digital business systems. Even a small benchmark can help show how a research idea can be translated into a reproducible technical workflow with clear assumptions and limitations.

## Repository structure

```text
financial-fraud-risk-benchmark/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
  outputs/
    .gitkeep
```

## Installation

```bash
git clone <your-repository-url>
cd financial-fraud-risk-benchmark
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

The experiment follows five steps:

1. Generate a synthetic transaction dataset with a reproducible random seed.
2. Split the dataset into stratified training and test sets.
3. Train a logistic-regression baseline with class balancing.
4. Train a random-forest classifier as the improved method.
5. Compare models using ROC-AUC, average precision, precision, recall, F1 score, and confusion matrix values.

## Example output

After running the experiment, the terminal prints a model comparison table similar to:

```text
Model comparison
                              roc_auc  average_precision  precision  recall      f1  positive_rate
baseline_logistic_regression   0.8200             0.1900     0.1100  0.7600  0.1900         0.0600
improved_random_forest         0.8700             0.2500     0.1800  0.6000  0.2800         0.0600
```

Exact values may vary slightly across dependency versions.

The experiment saves these files in `outputs/`:

- `synthetic_transactions.csv`
- `metrics.json`
- `roc_curve.png`
- `precision_recall_curve.png`
- `feature_importance.csv`
- `feature_importance.png`

## Limitations

This is a synthetic-data research prototype. It does not use real financial records and should not be treated as a deployable fraud detection system. The modeling setup is simplified and does not address operational review costs, legal compliance, fairness, or adversarial behavior.

## Future work

Possible extensions include temporal validation, supplier-network features, calibrated risk scores, cost-sensitive thresholds, drift analysis, and governance documentation.

## Disclaimer

This repository is a research prototype for demonstration and reproducibility. It is not financial advice, compliance guidance, or a production fraud detection tool.
