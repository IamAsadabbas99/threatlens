# ThreatLens evaluation

## Dataset and cleaning

Training and evaluation use the public CICIDS2017 `MachineLearningCVE` flow CSVs. The verified convenience mirror archive is SHA-256 `c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928`; the mirror is unofficial. Raw CSVs are not committed because the dataset is not redistributed by this repository.

The loader read 2,830,743 rows. Cleaning removed 331,200 exact duplicate rows, replaced 2,773 infinities, and retained 2,499,543 rows. It normalized attack labels into eight families and converted unavailable feature values to missing values for training-only median imputation. The input feature set contained 78 columns; the fitted preprocessor retained 61 after constant/duplicate filtering. Destination port remains a model feature.

The cleaned family counts were:

| Family | Flows |
|---|---:|
| BENIGN | 2,073,680 |
| DoS | 193,733 |
| DDoS | 128,016 |
| PortScan | 90,819 |
| Brute Force | 9,152 |
| Web Attack | 2,143 |
| Bot | 1,953 |
| Other | 47 |

Heartbleed and Infiltration were grouped into `Other`; that family is too rare for a reliable standalone conclusion.

## Random split protocol

A fixed-seed stratified sample of 600,000 flows was split 70/15/15:

| Split | Flows |
|---|---:|
| Train | 419,998 |
| Validation | 90,001 |
| Test | 90,001 |

All preprocessing was fitted on train only. Logistic Regression and Random Forest were compared with XGBoost. Baseline comparisons below use validation probabilities at threshold 0.5; hyperparameters were fixed in source rather than selected through an unreported search.

| Model | Recall | Precision | Macro F1 | ROC-AUC | PR-AUC | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9759 | 0.7444 | 0.9032 | 0.9868 | 0.9417 | 31.4 |
| Random Forest | 0.9973 | 0.9950 | 0.9977 | 0.9999 | 0.9997 | 109.9 |
| XGBoost | 0.9990 | 0.9955 | 0.9984 | 0.9999 | 0.9998 | 31.4 |

The selected XGBoost operating threshold was **0.99666363**, the highest validation threshold meeting the target recall of 0.95. ROC-AUC is the area under the receiver operating characteristic curve; PR-AUC is the area under the precision-recall curve.

## Held-out binary results

| Test threshold | Recall | Precision | F1 | Macro F1 | ROC-AUC | PR-AUC | False positives |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.996664 (selected on validation) | 0.9541 | 0.9988 | 0.9760 | 0.9856 | 0.99995 | 0.99981 | 17 |
| 0.5 | 0.9992 | 0.9950 | 0.9973 | 0.9983 | 0.99995 | 0.99981 | 77 |

At the selected threshold, the test confusion matrix is TN 74,649; FP 17; FN 704; TP 14,631. Threshold selection meets the requested recall target with 99.88% precision on this benchmark split. Risk score is probability × 100; it is not an attack-impact estimate.

Multiclass attack-family test macro F1 is 0.8475. Test support is BENIGN 74,666; Bot 70; Brute Force 330; DDoS 4,610; DoS 6,976; Other 2; PortScan 3,270; Web Attack 77. These sparse supports limit family-level conclusions.

The reported model-only single-flow inference latency is **1.65 ms per flow**, averaged over up to 1,000 individual calls on the local CPU. A separate local HTTP smoke check over 100 `/predict` calls measured p50 28.6 ms and p95 41.0 ms; that includes local HTTP overhead and is not a service-level guarantee.

## Temporal stress test

This is a distinct binary XGBoost experiment, not the production model. It used a stratified Monday–Thursday sample of 500,000 train and 100,000 validation flows, then a stratified Friday test of 150,000 flows. Preprocessing and threshold selection were independent of the primary run. The threshold selected on validation was 0.996229.

| Friday test metric | Result |
|---|---:|
| Recall | **0.0848** |
| Precision | 0.9994 |
| Macro F1 | 0.4715 |
| ROC-AUC | 0.7837 |
| PR-AUC | 0.7694 |

The 8.48% Friday recall is a major generalization failure. The strong randomized-split metrics must not be interpreted as expected production performance. This result motivates new temporal/independent-dataset evaluation before any operational deployment.

## Demo data and interpretation

The 500 dashboard flows are synthesized from aggregate per-family feature quantiles with bounded perturbation. They are labelled `synthetic_aggregate_quantiles`, contain no source-day field, and are not ground-truth test records. They do not feed evaluation metrics.

SHAP values are returned in XGBoost raw margin/log-odds space. They do not sum to the probability and do not establish causality. Evaluation outputs are stored in `reports/metrics.json`, `reports/model_comparison.csv`, `reports/data_quality.json`, and `reports/figures/`.

## Reproduction

```bash
python scripts/download_data.py
python -m src.model.train
python -m pytest -q
```

The downloader verifies the archive checksum before extraction. `python -m src.model.train --help` lists sampling, output paths, smoke-test, and temporal options.
