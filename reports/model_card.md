# ThreatLens Model Card

**Model version:** `2026.12.11-2e79a971`  
**Author:** Asad Abbas  
**Generated:** 2026-12-11T07:03:57+00:00

## Intended use

Analyst triage and educational evaluation of CICIDS2017-style flow records. This is a research prototype, not an autonomous blocking or production IDS.

## Model

- Binary XGBoost detector is authoritative for benign/malicious decisions.
- Attack-family XGBoost model supplies triage context only.
- Operating threshold: `0.996664`, selected on validation data for target recall 0.95.
- Training sample: 600,000 flows, seed 42.
- Feature count after preprocessing: 61.

## Binary test performance

- Recall: **0.9541**
- Precision: **0.9988**
- F1: **0.9760**
- Macro F1: **0.9856**
- ROC AUC: **1.0000**
- PR AUC: **0.9998**

## Data

CICIDS2017 public benchmark. 2,830,743 raw flows; 331,200 exact duplicates removed. Raw data is not redistributed with this repository. Demo examples are generated from aggregate feature quantiles and are not source rows.

## Limitations and risks

- CICIDS2017 is an older, controlled lab benchmark and does not represent modern production traffic or current threat prevalence.
- Randomized splits can overestimate performance on related flows; the separate Friday temporal stress test is reported in `metrics.json`.
- Rare Heartbleed and Infiltration observations are grouped into `Other` and are not reliably characterized.
- A high recall target may increase false positives; analysts must review alerts.
- SHAP explanations describe model log-odds contributions, not causality or probabilities.
- The model must not be used as the sole basis for blocking, attribution, or disciplinary action.

## Attack-family context

Multiclass macro F1: **0.8475**. Family classification is triage context and never overrides binary detection.

## Citation

Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani. "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization." ICISSP 2018.
