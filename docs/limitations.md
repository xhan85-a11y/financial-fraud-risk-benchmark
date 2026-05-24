# Limitations

This repository is a research prototype, not a production fraud detection system.

## Main limitations

1. The dataset is synthetic and does not represent any real bank, platform, customer group, or supplier network.
2. The label-generation process is simplified and cannot capture the full complexity of real financial fraud.
3. The model does not include temporal validation, concept drift monitoring, or adversarial adaptation.
4. The prototype uses standard tabular methods rather than graph learning or deep learning.
5. The feature set is intentionally small for clarity and reproducibility.
6. The evaluation focuses on predictive performance, not investigation workload, fairness, legal compliance, or operational cost.

## Future work

Potential extensions include:

- Temporal train/test splits for more realistic evaluation.
- Cost-sensitive thresholds for different review capacities.
- Supplier-transaction network features.
- Calibration analysis for risk-score reliability.
- Drift detection across simulated reporting periods.
- A model card or risk assessment document for governance review.
