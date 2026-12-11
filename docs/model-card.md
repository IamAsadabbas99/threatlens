# ThreatLens model card

**Author:** Asad Abbas

**Model version:** `2026.12.11-2e79a971`

**Generated:** 2026-12-11

**Model type:** binary XGBoost detector with a separate multiclass XGBoost triage classifier.

## Intended use

Offline educational evaluation and analyst triage of CICIDS2017-style network-flow feature records. The API accepts numeric flow features and returns a binary benign/malicious result, a probability-based risk score, a severity band, and optional attack-family/MITRE context.

This is a research/portfolio prototype, not a production network IDS, incident attribution system, or threat-intelligence source. It has not been validated on current production traffic.

## Out-of-scope use

Do not use ThreatLens as the sole basis for autonomous blocking, incident attribution, employment or disciplinary action, or any decision that materially affects a person or organization. Do not infer intent, identity, or causality from a feature contribution. A deployment needs independent validation, analyst review, monitoring, access controls, and a rollback plan.

## Training data and provenance

The model was trained and evaluated using CICIDS2017 `MachineLearningCVE` flow CSVs. The dataset contains benign and attack flows from a controlled lab environment. The convenience download uses an unofficial Hugging Face mirror of the public research dataset and verifies SHA-256 `c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928`.

The loader read 2,830,743 rows; 331,200 exact duplicate rows were removed; 2,773 infinities were replaced. The cleaned dataset contains 2,499,543 rows and 78 input feature columns. The 600,000-row modeling sample is split by attack family into 419,998 train, 90,001 validation, and 90,001 test flows. Preprocessing is fitted on training data only; the final feature list contains 61 columns.

Raw CICIDS2017 rows and real held-out records are not included in this repository. The 500 dashboard examples are synthetic feature vectors derived from aggregate per-family quantiles. They are marked `synthetic_aggregate_quantiles`, are not copied source records, and are not used in evaluation.

## Model and decision policy

- Binary XGBoost is authoritative for benign/malicious classification.
- A separate XGBoost multiclass model supplies attack-family context only after a malicious binary decision.
- If the family model predicts `BENIGN` while binary output is malicious, the API reports `Unclassified`.
- Threshold: `0.99666363`, selected on validation for target malicious recall ≥0.95.
- Risk score: malicious probability × 100, rounded to one decimal; it does not represent impact.
- Severity: high at probability ≥0.85; medium ≥0.60; low at or above the operating threshold; `none` for a benign verdict.
- SHAP is computed for the binary model in raw margin/log-odds space. It is explanatory, not causal, and does not sum to probability.

## Random-split and temporal evaluation

On the randomized held-out test at the selected threshold: recall 0.9541, precision 0.9988, F1 0.9760, macro F1 0.9856, ROC-AUC 0.99995, PR-AUC 0.99981, and 17 false positives. At threshold 0.5, recall is 0.9992 and there are 77 false positives. Model-only single-flow inference was 1.65 ms per flow on the local CPU.

**Important temporal result:** a separate Monday–Thursday train/validation to Friday test experiment achieved only **0.0848 recall** on 150,000 Friday flows at its own validation-selected threshold. This demonstrates severe time/distribution shift. Random-split scores do not establish production generalization. See [`evaluation.md`](evaluation.md) for the full metrics, protocol, and class supports.

The attack-family model has test macro F1 0.8475. `Other` has only two test examples, so per-family metrics for rare classes are not reliable.

## Limitations, bias, and ethical considerations

- CICIDS2017 is an older controlled benchmark and does not represent current network diversity, benign prevalence, attack evolution, or enterprise configurations.
- A random split can place related flows in different splits and overstate generalization; the Friday result confirms this risk.
- Class imbalance is substantial. Rare labels were consolidated into `Other`; the model cannot be expected to recognize them reliably.
- The operating threshold was selected to meet a recall target on validation; a threshold optimized for one dataset may not suit another prevalence or operational cost.
- Synthetic demonstration flows are useful only to exercise the UI, not to infer detection performance.
- SHAP may encourage overinterpretation. Contributions explain the model’s output for one vector, not causal attack mechanisms.
- False negatives can conceal attacks; false positives can consume analyst time. Human review is required.

## Maintenance and monitoring

Before any operational deployment, evaluate on independently collected and recent traffic, with temporal and environment-held-out splits. Reassess calibration, alert volume, per-family support, and false-positive costs with the intended operators. Monitor data and score drift, version artifacts, review false positives/negatives, and retrain only with documented provenance and a fresh held-out evaluation. Retire the model if performance or data provenance cannot be verified.

## Citation and licensing

Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani. “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.” *ICISSP*, 2018. See the [official CICIDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html). The source dataset has separate terms and is not redistributed here. ThreatLens code is MIT-licensed; see [`../LICENSE`](../LICENSE).
