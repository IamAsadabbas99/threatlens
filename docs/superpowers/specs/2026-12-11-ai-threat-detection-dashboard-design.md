# ThreatLens — Design Document

- **Date:** 2026-12-11
- **Project:** AI-Powered Threat Detection Dashboard
- **Working name:** ThreatLens
- **Author:** Asad Abbas
- **Status:** Approved 2026-12-11
- **Selected approach:** A — SOC-grade product
- **Dataset verified locally:** CICIDS2017 `MachineLearningCSV` mirror, 2,830,743 rows, 79 columns, 15 raw label values

## 1. Intent

Build a portfolio-quality, end-to-end network threat detection product for UK AI/ML and cybersecurity hiring managers. It must demonstrate data engineering, leakage-aware ML evaluation, explainable inference, API engineering, analyst-facing product design, testing, and reproducible deployment.

This is not a notebook with a UI bolted on. The primary artifact is a working product with a credible model card.

## 2. Why

SOC teams face alert overload and opaque ML tools. Most public CICIDS2017 projects stop at accuracy scores, use random splits that overstate real-world performance, and ship no usable interface. ThreatLens will:

- Prioritize recall on malicious traffic and make the precision trade-off visible.
- Explain every alert with SHAP so an analyst can see why a flow was flagged.
- Present honest evaluation, including a temporal stress test.
- Run from a clean clone with committed artifacts, without requiring the 1 GB raw dataset.
- Document intended use and limitations rather than claiming production readiness.

## 3. Goals

- Train and compare a Logistic Regression baseline, Random Forest, and XGBoost.
- Deploy binary benign/malicious detection with an operating threshold targeting ≥0.95 malicious recall.
- Add attack-family classification and MITRE ATT&CK mapping for triage context.
- Serve predictions and explanations through FastAPI with validated input.
- Deliver a four-page analyst dashboard: Overview, Alerts, Flow Inspector, Model Card.
- Package API and dashboard with Docker Compose.
- Commit lean model/report/sample artifacts so the demo starts without retraining.
- Pass automated tests and provide a repeatable training path.
- Produce README, architecture diagram, model card, metrics, screenshots/GIF, and a clear "next steps" section.

### Success targets

| Metric | Target |
|---|---|
| Malicious recall on held-out test at operating threshold | ≥ 0.95 |
| Malicious precision at operating threshold | ≥ 0.90 |
| Binary macro F1 | ≥ 0.93 |
| Single-flow API latency (excluding SHAP) | < 200 ms |
| API SHAP explanation latency | < 500 ms |
| Dashboard first meaningful render with API running | < 3 s locally |
| Fresh `docker compose up` after clone | Starts without manual steps |
| Tests | All pass |

The temporal stress-test score will be reported honestly and is not required to meet the primary targets.

## 4. Non-goals

- Real-time packet capture, live network tap, or PCAP ingestion.
- SIEM integration (Splunk, Wazuh, Elastic).
- Authentication, multi-tenancy, or role-based access control.
- Model retraining automation, drift detection, or a full MLOps platform.
- Deep learning or a stacking ensemble merely to appear sophisticated.
- Production SLA or claims that this is safe to deploy on a real network.
- Committing raw CICIDS2017 rows, PCAPs, or a redistributable copy of the dataset. The demo uses a clearly labelled synthetic/perturbed sample.

## 5. Anti-goals

These would make the project worse even if it technically works:

- Reporting inflated random-split metrics without acknowledging duplicate and temporal leakage.
- Algorithmic complexity that cannot be explained in the README.
- A dashboard with no error states or a hard dependency that prevents the Overview from loading.
- Committing multi-gigabyte processed arrays or raw data.
- Fetching secrets, contacting external services at runtime, or requiring cloud credentials.
- Hiding false positives or minority-class weaknesses.

## 6. Constraints

- Windows development environment; Python 3.11 available.
- Docker is not installed on the development machine. Compose files can be authored and validated syntactically, but container execution must be verified later or in CI.
- 32 GB RAM, CPU-only.
- Dataset files are local under `data/raw/MachineLearningCVE/` and must remain gitignored.
- Public CICIDS2017 labels contain mojibake (`Web Attack � ...`), leading/trailing spaces, and two duplicate `Fwd Header Length` columns.
- Heartbleed (11 rows) and Infiltration (36 rows) are too rare for reliable class-level evaluation.
- Deployment to a permanent public URL requires a hosting account/credentials that are not available yet. The design must be deployable and document the steps; the live URL is not guaranteed in this build.

## 7. Approaches considered

### A — SOC-grade product (selected)

A real deployable product with binary detection, attack-family triage, honest evaluation, explainability, and a polished four-page dashboard. Adds temporal stress testing and CI beyond the PRD.

- **Pros:** Strongest portfolio story, differentiated from public comparables, demonstrates engineering judgment.
- **Cons:** More work than the PRD minimum; model training and dashboard polish take time.

### B — PRD minimum

Binary classifier, stratified split, three dashboard pages, basic Docker and README.

- **Pros:** Lower risk and faster.
- **Cons:** Indistinguishable from many existing repos; does not satisfy the request to be better than comparable projects.

### C — Research flagship

Stacking ensemble, SMOTE inside folds, probability calibration, LIME plus SHAP, drift monitoring, batch CSV upload, six pages.

- **Pros:** Maximum research surface.
- **Cons:** Higher chance of fragile training, bloated artifacts, and a demo that is hard to explain. Complexity would distract from the product and evaluation quality.

Approach A was chosen because it wins on demonstrable engineering and product quality, not on model complexity.

## 8. Chosen design

### 8.1 Product surface

Brand: **ThreatLens**. Dark, analyst-console aesthetic. Restrained colour, monospace data, clear severity badges, no neon "hacker" clichés.

1. **Overview**
   - Dataset provenance and observed flow counts.
   - Model comparison table with the operating threshold.
   - Binary confusion matrix, ROC curve, PR curve.
   - Attack-family distribution.
   - Temporal stress-test result with a plain-language caveat.
2. **Alerts**
   - Scored benchmark flows, predicted malicious only by default.
   - Filter by attack family, severity, destination port, and minimum risk.
   - Sortable table by risk score.
   - Risk/severity badges and MITRE ATT&CK context.
   - Clear "benchmark replay, not live capture" label.
3. **Flow Inspector**
   - Select a scored flow or enter a flow record.
   - Prediction, probability, threshold, attack family, severity, MITRE mapping.
   - Top SHAP contributions for the malicious probability, signed and ranked.
   - Raw feature values table.
   - Benchmark ground-truth label shown separately and explicitly marked unavailable in production.
   - Friendly API-unavailable state.
4. **Model Card**
   - Dataset provenance and preprocessing summary.
   - Intended use, out-of-scope use, metrics, limitations, ethical considerations.
   - Evaluation methodology, including duplicate handling and temporal holdout.
   - Maintenance and retraining notes.
   - Dataset citation and code license.

### 8.2 Architecture

```text
CICIDS2017 CSVs (not committed)
        │
        ▼
Data loader + cleaner + duplicate removal + label normalisation
        │
        ▼
Deterministic stratified sample → 70/15/15 train/validation/test
        │                         └── separate Mon–Thu → Friday stress test
        ▼
Logistic Regression / Random Forest / XGBoost comparison
        │
        ▼
Artifacts: binary XGBoost, multi-class XGBoost, preprocessor metadata,
threshold, metrics, curves, scored sample, SHAP background
        │
        ├──────────────────────┐
        ▼                      ▼
FastAPI /predict /explain   Streamlit dashboard
        │                      │
        └──────── Docker Compose ┘
```

The training pipeline runs offline. The API loads committed artifacts at startup. The dashboard reads committed metrics/sample tables and calls the API for inspector predictions and explanations.

### 8.3 Data pipeline decisions

- Normalize labels: strip whitespace, replace mojibake with `-`, map the three Web Attack subtypes to one family.
- Binary target: `BENIGN` = 0, every attack = 1.
- Attack families: `BENIGN`, `Bot`, `Brute Force`, `DDoS`, `DoS`, `Other`, `PortScan`, `Web Attack`.
  - `Heartbleed` and `Infiltration` map to `Other` because of extreme rarity.
  - FTP-Patator and SSH-Patator → `Brute Force`.
  - DoS Hulk, GoldenEye, slowloris, Slowhttptest → `DoS`.
  - Web Attack variants → `Web Attack`.
- Drop exact duplicate rows before sampling and splitting. Record removed count.
- Replace `±inf` with `NaN`; record counts. Fit median imputation on the training split only.
- Drop constant columns, exact duplicate columns, and any identifier/timestamp columns if present. Destination port is retained as a legitimate flow feature.
- Use a reproducible stratified sample capped at 600,000 rows for model training. The cleaned dataset totals 2.83M flows; the full count and sampling rationale are reported.
- Split the sample 70/15/15 with stratification and a fixed seed.
- Class imbalance: class weights / `scale_pos_weight` for tree models; no SMOTE in the primary pipeline. This avoids synthetic leakage and keeps inference consistent. Justification documented in README/model card.
- Temporal stress test: a separate binary XGBoost experiment. Fit preprocessing on a 500,000-row stratified Monday–Thursday training sample, use a 100,000-row Monday–Thursday validation sample to select its own threshold, and evaluate on a 150,000-row stratified Friday sample. Do not reuse the production feature selection, imputation values, or threshold. This is clearly labelled as a generalisation stress test, not the production model.

#### Dataset download

- `scripts/download_data.py` fetches the verified Hugging Face mirror of the official `MachineLearningCSV.zip` without credentials:
  `https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/MachineLearningCSV.zip`
- Expected archive SHA-256: `c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928`.
- The script verifies the checksum, extracts into `data/raw/MachineLearningCVE/`, refuses to overwrite unexpectedly, and prints the official UNB citation. The README also documents manual placement and the official source.
- The mirror is unofficial; the README identifies it as a convenience mirror for the public research dataset.

### 8.4 Modelling and evaluation

- **Baseline:** Logistic Regression with median imputation and StandardScaler.
- **Comparison:** Random Forest with balanced class weights.
- **Production:** XGBoost binary classifier with histogram tree method and `scale_pos_weight`.
- **Attack family:** XGBoost multi-class model trained on the same split.
- Fixed random seed. Hyperparameters fixed in code, not tuned through an unreported search.
- Threshold selection on validation data: choose the highest threshold that achieves ≥0.95 malicious recall; report test performance at both 0.5 and the operating threshold.
- Report: confusion matrices, per-class precision/recall/F1/support, macro and weighted F1, ROC-AUC, PR-AUC, alert volume, false-positive count, inference latency, and temporal stress-test metrics.
- Persist curves and class distributions needed by the dashboard.
- Explain the binary XGBoost model with `shap.TreeExplainer(..., model_output="raw")`. Return contributions in **log-odds (margin) space**, with `output_space: "log_odds"` and an additive base value. The dashboard labels the chart "impact on attack log-odds" and explicitly notes that log-odds do not sum to the displayed probability. Top 10 contributions are returned; the UI shows the top 5.

### 8.5 Artifacts

Committed under `artifacts/` and `reports/`, kept lean:

- `model_binary.json` or `.ubj` — production XGBoost binary model.
- `model_multiclass.json` or `.ubj` — attack-family model.
- `preprocessor.joblib` or JSON metadata — selected features, median fill values, dropped columns, label maps, threshold, model version.
- `metrics.json` — all model metrics and evaluation metadata.
- `reports/figures/` — confusion matrix, ROC, PR, class balance.
- `reports/demo_flows.parquet` — 500 clearly labelled synthetic/perturbed demo flows with precomputed predictions, probabilities, attack families, severity, and feature values for the Alerts and Flow Inspector demo.
- `reports/data_quality.json` — cleaning and class-balance statistics.

The raw dataset, real held-out rows, processed full arrays, and notebooks with embedded large outputs are not committed.

#### Demo-data licensing decision

The official CICIDS2017 page makes the dataset available for researchers and requires citation but does not grant an explicit redistribution licence. To avoid ambiguity:

- Do not commit raw CICIDS2017 rows or derived real test rows.
- Generate `demo_flows.parquet` from class-level feature statistics plus bounded perturbation, with no IP addresses, payloads, or verbatim records.
- Label the data "Synthetic demo flows derived from aggregate CICIDS2017 distributions" on every page that displays it.
- Generate a local `reports/evaluation_sample.parquet` from the real held-out test set when the raw dataset is present. This file is gitignored and is only for local inspection.
- Overview metrics always come from the real test set; the demo sample never drives headline metrics.
- The Model Card states this distinction and cites the dataset paper.
- If the user later confirms redistribution terms, a real sample can replace the synthetic demo; this is not the default.

### 8.6 API

- `GET /health` — liveness plus artifact-loaded status.
- `GET /model-info` — model version, feature count, threshold, metrics summary.
- `POST /predict` — validated binary prediction plus triage context.
- `POST /explain` — same response plus top signed SHAP contributions and base value.
- OpenAPI docs at `/docs`.
- Pydantic request validation:
  - `features` dictionary of exactly the model's required numeric features.
  - Rejects missing required features, unknown features, NaN/inf, and payloads over 200 fields.
  - Returns 422 with a precise, safe error message.
- Structured JSON logging with request ID, latency, outcome, and model version. No raw client payloads in logs.
- Narrow CORS configured for the dashboard; health endpoint unprotected.
- Inference runs in-process from loaded artifacts. SHAP explainer is cached.

#### Prediction contract

| Field | Semantics |
|---|---|
| `label` | `"malicious"` when malicious probability ≥ operating threshold, else `"benign"` |
| `probability` | Binary XGBoost malicious-class probability, 0–1 |
| `operating_threshold` | Validation-selected threshold, 0–1 |
| `risk_score` | `round(probability × 100, 1)`; probability only, no attack-impact multiplier |
| `severity` | `"high"` if probability ≥ 0.85; `"medium"` if ≥ 0.60; `"low"` if ≥ operating threshold; `"none"` when benign |
| `attack_family` | `BENIGN` when the binary label is benign; otherwise the multi-class top class. If the multi-class model predicts `BENIGN` while binary is malicious, return `Unclassified`. |
| `attack_family_confidence` | Multi-class probability for the selected family; `null` when benign |
| `mitre` | Object with `tactic`, `technique_id`, `technique_name`, and `url`, or `null` |

MITRE mapping is one primary technique per non-benign family:

- Bot: Command and Control, T1071 Application Layer Protocol
- Brute Force: Credential Access, T1110 Brute Force
- DDoS: Impact, T1498 Network Denial of Service
- DoS: Impact, T1499 Endpoint Denial of Service
- PortScan: Discovery, T1046 Network Service Discovery
- Web Attack: Initial Access, T1190 Exploit Public-Facing Application
- `Other` and `Unclassified`: `mitre = null`, because mapping rare/uncertain traffic would overclaim.

The binary model is authoritative for malicious/benign. The multi-class model only supplies triage context after a malicious verdict.

#### Explanation contract

`POST /explain` adds:

- `explanation.output_space: "log_odds"`
- `explanation.base_value` — expected model margin
- `explanation.contributions` — top 10 objects with `feature`, `value`, `shap_value`, and `direction`
- The sum of all contributions plus the base value equals the model margin, not the probability.
- UI copy states this explicitly; no probability-space transformation is applied.

### 8.7 Dashboard implementation

- Streamlit multipage, four pages.
- Shared API client with timeout, error handling, and retry-free predictable failure messages.
- Overview metrics and real test-set charts come from committed report artifacts, so they remain useful if the API is briefly unavailable.
- Alerts uses the committed synthetic demo sample and labels it as such; it does not claim to show real captured traffic.
- Flow Inspector exercises the real API for prediction and SHAP. The selection list comes from the synthetic demo sample, and the benchmark-style labels are marked as demo-only.
- The Overview attack-family distribution uses real test-set predictions, not the demo sample. This distinction is labelled on the page.
- No dashboard-side model loading or duplicated inference logic.
- Theme and component CSS kept in one module; reusable metric, badge, and empty-state components.
- Use Plotly for interactive charts; tables use Streamlit dataframes.
- Accessibility: labels on all controls, colour is not the only severity signal, sufficient contrast.

### 8.8 Packaging and reproducibility

- Python 3.11, pinned runtime and dev requirements.
- Separate API and dashboard Dockerfiles, both running as non-root.
- Docker Compose with health checks and `depends_on: condition: service_healthy`.
- API and dashboard images contain only required source and artifacts; raw data is excluded via `.dockerignore`.
- Environment variables: `THREATLENS_API_URL`, `THREATLENS_LOG_LEVEL`, optional model directory.
- One-command local training:
  1. `python scripts/download_data.py`
  2. `python -m src.model.train`
- One-command serving: `docker compose up --build`.
- Local serving documented separately for Windows.
- CI: Ruff lint/format check and pytest on push. Optional Docker build job.
- Git initialized, MIT license, `.gitignore`, `.dockerignore`, no secrets.

### 8.9 Testing

- Unit tests: label normalisation, rare-class mapping, duplicate dropping, inf/NaN handling, feature selection, threshold selection, severity/risk mapping, MITRE mapping.
- API tests: health, valid predict, valid explain, missing feature, unknown feature, non-finite value, oversized payload, model version present.
- Artifact contract tests: preprocessor feature order matches model input; dashboard sample has required columns; metrics keys present.
- Dashboard smoke tests where practical with Streamlit's app testing utilities.
- Test fixtures are small and synthetic; tests do not require the raw dataset or a running Docker daemon.

### 8.10 Documentation and showcase

- README: pitch, live demo/screenshot placeholder, architecture diagram, quick start, results table, methodology, limitations, what I'd do next.
- Model card: required sections.
- `docs/architecture.md`, `docs/evaluation.md`, `docs/model-card.md`.
- `reports/model_comparison.csv` and `reports/metrics.json` generated by training.
- Screenshots of all four pages captured from the running app; a short GIF optional.
- Explicit note on the development environment lacking Docker and where container verification is still required.
- Citation for CICIDS2017 and acknowledgement of design inspiration from reviewed public projects, without copying their code.

### 8.11 Security and privacy of this app

- No secrets committed or required at runtime.
- Pydantic validation and bounded payload size.
- CORS does not default to `*`.
- Containers run non-root.
- Raw network flows can contain sensitive operational data; documentation warns against sending real customer traffic to the public demo.
- The public demo uses only synthetic flows derived from aggregate CICIDS2017 statistics, plus real aggregate evaluation metrics.
- Dependency pinning and a basic vulnerability scan command documented.

## 9. Key parameters

| Parameter | Value |
|---|---|
| Random seed | 42 |
| Raw dataset | 2,830,743 rows, 79 columns |
| Modelling sample cap | 600,000 flows |
| Split | 70% train / 15% validation / 15% test |
| Recall target | 0.95 |
| Binary decision rule | probability ≥ validation-selected threshold |
| Attack families | 8 (including BENIGN and Other) |
| API framework | FastAPI + Pydantic v2 |
| Dashboard | Streamlit + Plotly |
| Explainability | SHAP TreeExplainer, log-odds, API top 10 / UI top 5 |
| Deployment | Docker Compose |

## 10. Build order

1. Repository scaffolding, configuration, pinned dependencies, data download script.
2. Cleaning, sampling, EDA statistics, and data-quality report.
3. Training and comparison pipeline; artifact export; metrics and figures.
4. Inference/explain library and FastAPI service with tests.
5. Dashboard pages and shared components.
6. Dockerfiles, Compose, CI, linting.
7. Documentation, model card, screenshots, final verification.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Random-split metrics overstate performance | Deduplicate, disclose limitation, add temporal stress test |
| Rare attack classes distort macro metrics | Merge into `Other`, report support, focus on binary headline |
| Full dataset exhausts memory/time | Deterministic 600k stratified sample; full-data stats reported |
| XGBoost/model artifacts bloat repo | Native JSON/UBJ export, lean artifact set, no arrays |
| Container networking breaks demo | Service-name URL, health checks, documented `.env` |
| Docker unavailable locally | Validate config and local processes; note unverified container step clearly |
| Streamlit cold start exceeds 3 s | Cache artifacts, keep pages lean, measure warm start and disclose cold-start |
| API unavailable during review | Overview/Alerts degrade gracefully; inspector shows actionable error |
| Dataset licensing misunderstanding | Do not redistribute raw rows; ship synthetic demo flows; cite source and licence terms |
| Live deployment not possible without account | Provide deploy-ready config and explicit hosting instructions; request credentials only if a public URL is required |

## 12. Acceptance criteria

- `docker compose config` is valid; a clean-machine Compose run is documented and verified when Docker is available.
- API and dashboard run locally through documented commands.
- `POST /predict` returns a validated binary prediction, attack family, risk, and probability.
- `POST /explain` returns top SHAP contributions.
- Overview metrics match `reports/metrics.json`.
- Alerts filtering/sorting behave correctly.
- Flow Inspector shows a real SHAP explanation for the selected flow.
- Test-set malicious recall ≥ 0.95 at the documented operating threshold, or a documented, evidence-based explanation if unreachable.
- Precision, macro F1, ROC-AUC, PR-AUC, and temporal stress-test results are reported.
- `pytest` passes without the raw dataset.
- README contains architecture, setup, results, limitations, and next steps.
- No secrets or raw dataset files are committed.
- MIT license and `.gitignore` present.

## 13. Left to the builder

- Exact hyperparameters after validating runtime and artifact size.
- Exact visual styling, chart choices, and copy, consistent with the dark analyst-console direction.
- Whether model artifacts use XGBoost JSON or UBJ.
- Whether a small Streamlit API-unavailable fallback explanation view is worth adding; the default is a clear error state.
- Exact synthetic demo-flow generator; it must produce valid non-negative flow statistics and remain clearly labelled.
- Test fixture shape and exact dashboard smoke-test depth.
- Whether to include a notebook export in addition to scripts; scripts and generated reports are authoritative.

## 14. Open product questions

1. **Hosting:** the user wants the repository published to their GitHub account. GitHub credentials and the intended repository URL are required at deployment time. A permanent Streamlit/Render/Fly public demo still requires a provider account; until then the deliverable is locally runnable and deploy-ready.
2. **Author identity:** resolved — Asad Abbas.
