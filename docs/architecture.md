# ThreatLens architecture

ThreatLens separates offline benchmark training from inference and presentation. The checked-in model bundle and reports let a clean clone run without the raw CICIDS2017 dataset.

## Data and training path

```mermaid
flowchart LR
    A[Local CICIDS2017 CSVs] --> B[Load and normalize labels]
    B --> C[Remove exact duplicates; replace infinities]
    C --> D[Stratified sample, maximum 600,000 flows]
    D --> E[70/15/15 stratified split]
    E --> F[Fit imputation and feature filtering on train only]
    F --> G[Logistic Regression / Random Forest / XGBoost]
    G --> H[Select XGBoost threshold on validation]
    H --> I[Held-out test metrics and figures]
    D --> T[Independent Mon–Thu / Friday stress test]
    G --> J[Model artifacts and metadata]
    I --> K[Metrics, comparison, and model card]
    D --> L[Aggregate family quantiles]
    L --> M[Synthetic demo flow generation]
```

The raw dataset stays under ignored `data/raw/`. The loader normalizes the published label variants, removes exact duplicates, and replaces infinities with missing values. Median imputation, constant/duplicate feature filtering, and feature ordering are fitted from training data and serialized in `artifacts/preprocessor.joblib`. Validation chooses the binary model threshold; the held-out test is used for final reporting only.

The separate temporal run uses its own Monday–Thursday train and validation subsets, preprocessing, threshold, and Friday test subset. It is not the deployed model. Its poor Friday recall is an explicit generalization warning.

## Artifacts and synthetic demo data

`artifacts/` contains the binary XGBoost model, multiclass triage model, preprocessing object, and JSON metadata. The loader checks artifact version, required metadata, feature order, imputation values, and model feature count before inference.

`reports/` contains aggregate metrics, model comparison, data-quality counts, small evaluation figures, a model card, and 500 synthetic demo flows. Demo feature values are sampled from bounded per-family quantile summaries; no raw row is copied. The demo file has no source-day or source-IP values and is labelled `synthetic_aggregate_quantiles`. It is only for dashboard interaction, never evaluation.

## Inference service

FastAPI loads one artifact bundle into process memory at startup. `POST /predict` validates an exact feature map and returns the authoritative binary label, malicious probability, validation-selected threshold, risk score, severity, and optional family/MITRE context. Multiclass output is only triage context: a binary-malicious flow with a `BENIGN` multiclass result becomes `Unclassified`.

`POST /explain` returns the same prediction plus the ten largest signed SHAP contributions and an additive base value in raw XGBoost margin space (`log_odds`). SHAP is created lazily and cached. The log-odds values are not probability points and are not causal evidence.

`GET /health` reports whether a valid model bundle loaded. `GET /model-info` returns version, feature count, threshold, family names, and a concise metric summary. Request logs contain a request ID, path, status, latency, outcome, and model version; raw feature values are not logged. CORS is restricted to configured dashboard origins.

## Dashboard

The Streamlit app reads committed metrics and synthetic demo flows. Overview charts and model cards always use real evaluation reports. Alerts filter and export only synthetic examples. Flow Inspector can call the local API for live SHAP values, but retains the precomputed demo prediction when the API is offline. The UI labels benchmark data and the weak temporal result so it cannot be confused with live monitoring.

## Runtime topology

Docker Compose runs a non-root API container on port 8000 and a non-root dashboard container on port 8501. The dashboard calls the API over the Compose network (`http://api:8000`); the host ports bind to loopback by default. The dashboard waits for API health. GitHub Actions runs tests/lint and builds both images; Docker was not available on the development machine for local image execution.

## Main interfaces

- Training: `train_models(data_dir, artifacts_dir, reports_dir, max_rows=600_000, seed=42, temporal=True)`.
- Inference: `ThreatDetector.load(artifacts_dir)`, `.predict(features)`, `.explain(features)`.
- API: `GET /health`, `GET /model-info`, `POST /predict`, `POST /explain`.
- Dashboard data: `load_metrics(path)`, `load_demo_flows(path)`, and `filter_alerts(frame, families, severities, min_risk, destination_port)`.
