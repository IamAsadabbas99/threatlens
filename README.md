# ThreatLens

**Explainable flow-level network threat detection, with its validation limits made visible.** CICIDS2017 → leakage-aware preprocessing → XGBoost + SHAP (SHapley Additive exPlanations) → FastAPI → Streamlit analyst console.

[![CI](https://github.com/IamAsadabbas99/threatlens/actions/workflows/ci.yml/badge.svg)](https://github.com/IamAsadabbas99/threatlens/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** [Asad Abbas](https://github.com/IamAsadabbas99) · **Status:** research/portfolio prototype; not a production IDS.

> **Important evaluation caveat:** the random held-out split reaches 95.41% malicious recall, but the independent Friday test reaches only **8.48% recall**. The strong random-split result does not transfer to the Friday traffic distribution. See [Evaluation](docs/evaluation.md) before interpreting the headline scores.

## Dashboard pages and screenshots

The four pages are **Overview**, **Alerts**, **Flow Inspector**, and **Model Card**. Alert examples are synthetic flows derived from aggregate CICIDS2017 quantiles; they are not live traffic or copied source rows.

![ThreatLens overview showing test metrics, model comparison, and evaluation charts](docs/screenshots/overview.png)

More real page captures: [Alerts](docs/screenshots/alerts.png) · [Flow Inspector](docs/screenshots/flow-inspector.png) · [Model Card](docs/screenshots/model-card.png).

## Live demo

There is **no hosted public demo URL yet**. To try the complete app locally, start it with Docker Compose as shown below. This avoids advertising a placeholder URL as a working service.

## Evaluation results

The production binary XGBoost model was trained on a fixed, stratified 600,000-flow sample. The 70/15/15 split contains 419,998 training, 90,001 validation, and 90,001 held-out test flows. The operating threshold was selected on validation data to target at least 0.95 malicious recall.

| Held-out test operating point | Threshold | Malicious recall | Precision | Macro F1 | False positives |
|---|---:|---:|---:|---:|---:|
| Validation-selected | 0.996664 | **95.41%** | **99.88%** | **98.56%** | 17 |
| Default comparison point | 0.500000 | 99.92% | 99.50% | 99.83% | 77 |

At the selected threshold, ROC-AUC is 0.99995, PR-AUC is 0.99981, and binary F1 score is 0.97595. The local model-only single-flow inference measurement was **1.65 ms per flow**. The API also handled 100 HTTP requests with a median (p50) of 28.6 ms and a 95th-percentile (p95) of 41.0 ms on the development machine. These are benchmark measurements, not service-level guarantees.

The attack-family model is triage context only (test macro F1 0.8475). The binary model remains authoritative for benign/malicious decisions. Rare `Other` families have little support: the held-out test contains two `Other` flows.

### Temporal generalization stress test

This separate binary experiment used 500,000 Monday–Thursday training flows, 100,000 Monday–Thursday validation flows, and 150,000 Friday test flows. Its validation-selected threshold was 0.996229. On Friday, recall was **8.48%**, precision 99.94%, macro F1 0.4715, ROC-AUC 0.7837, and PR-AUC 0.7694. This is a substantial distribution/time-shift failure, not a result to hide or average into the random-split score. The model requires new temporal and out-of-dataset evaluation before operational use.

Metrics come from the real held-out test set. Synthetic demo flows never contribute to headline model scores. Detailed protocol and class support are in [`docs/evaluation.md`](docs/evaluation.md), the [model card](docs/model-card.md), and `reports/metrics.json`.

## Start the application locally

Requirements: Python 3.11. The committed model, evaluation reports, and synthetic demo flows let you run the dashboard without downloading CICIDS2017.

### Docker Compose (recommended)

```bash
git clone https://github.com/IamAsadabbas99/threatlens.git
cd threatlens
docker compose up --build
```

Open the dashboard at <http://localhost:8501>, API docs at <http://localhost:8000/docs>, and health at <http://localhost:8000/health>. Containers run as non-root users. Docker was unavailable on the development machine; image builds are configured in GitHub Actions.

### Python

```bash
# Create and activate a Python 3.11 environment.
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux instead:
# source .venv/bin/activate

python -m pip install -r requirements-dev.txt
```

Start the API in one terminal:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Start the dashboard in another terminal:

```bash
streamlit run src/dashboard/app.py
```

The default API URL is `http://127.0.0.1:8000`. Configure `THREATLENS_API_URL` if the API is elsewhere. For separate browser deployments, set `THREATLENS_CORS_ORIGINS` to the trusted Cross-Origin Resource Sharing (CORS) origins. When the API is unavailable, the Flow Inspector continues to show the saved synthetic prediction and explains how to retry the live explanation.

To regenerate the four screenshots with an installed Chrome or Edge browser:

```bash
python scripts/capture_screenshots.py
```

## Deployment

For a hosted setup, deploy the API container from `docker/Dockerfile.api` and make its health endpoint reachable to the dashboard. Deploy the Streamlit app from `src/dashboard/app.py` (Streamlit Community Cloud or another Python host) with the committed `artifacts/model_metadata.json` and `reports/` files present. Set `THREATLENS_API_URL` to the hosted API URL and configure that API’s `THREATLENS_CORS_ORIGINS` to the exact dashboard origin. Keep the API private or behind appropriate access controls; the current prototype does not implement user authentication.

Docker Compose is the supported all-local deployment. Pushing a semantic version tag such as `v1.0.0` triggers `.github/workflows/publish-images.yml`, which builds API and dashboard images in GitHub Container Registry (GHCR). The `v1.0.1` images were published, but both packages currently remain private. To allow anonymous pulls, the package owner must change each package’s visibility in GitHub settings. No hosted live service is currently claimed.

## Train and evaluate CICIDS2017

Training requires the raw public CICIDS2017 `MachineLearningCVE` CSV files, which are intentionally not committed. The downloader fetches an **unofficial convenience mirror** of the public research dataset, verifies its SHA-256, and safely extracts the files:

```bash
python scripts/download_data.py
python -m src.model.train
```

The full training command uses seed 42, a 600,000-row cap, random 70/15/15 evaluation, baseline comparison, a separate Monday–Thursday-to-Friday stress test, and generates artifacts under `artifacts/` and `reports/`. To run a smaller development smoke test:

```bash
python -m src.model.train --max-rows 20000 --no-temporal --quick
```

Do not commit `data/raw/`, held-out source rows, `.env`, or credentials. The model card and [architecture notes](docs/architecture.md) describe cleaning, duplicate removal, missing-value handling, and training-only imputation.

## API reference

Endpoints: `GET /health`, `GET /model-info`, `POST /predict`, and `POST /explain`. Requests must contain exactly the model’s required finite numeric features; unknown, missing, non-finite, or oversized payloads receive a safe 422 response. OpenAPI documentation is available at `/docs`.

The feature vector is intentionally exact and contains 61 fields. This example obtains it from a clearly labelled synthetic demo flow rather than presenting an incomplete request as runnable:

```python
import json
from pathlib import Path

import pandas as pd
import requests

metadata = json.loads(Path("artifacts/model_metadata.json").read_text())
row = pd.read_parquet("reports/demo_flows.parquet").iloc[0]
features = {name: float(row[name]) for name in metadata["feature_names"]}

prediction = requests.post(
    "http://127.0.0.1:8000/predict", json={"features": features}, timeout=5
).json()
explanation = requests.post(
    "http://127.0.0.1:8000/explain", json={"features": features}, timeout=10
).json()
print(prediction["label"], prediction["probability"], prediction["severity"])
print(explanation["output_space"], explanation["contributions"][:5])
```

`/explain` returns top signed SHAP contributions in **log-odds space**. They explain model behavior; they are not causal evidence and do not sum to the displayed probability. API request logs include request ID, latency, outcome, and model version, never raw request features.

## System architecture

```mermaid
flowchart LR
    A[Local CICIDS2017 CSVs] --> B[Load, normalize labels, deduplicate]
    B --> C[Stratified 600k sample]
    C --> D[70/15/15 split]
    C --> T[Independent Mon–Thu to Friday stress test]
    D --> E[Median imputation and feature selection fit on train only]
    E --> F[Logistic Regression / Random Forest / XGBoost]
    F --> G[Validation threshold selection]
    G --> H[Lean model artifacts and test reports]
    H --> I[FastAPI predict and SHAP explain]
    H --> J[Streamlit Overview and synthetic demo replay]
    I --> J
```

See [`docs/architecture.md`](docs/architecture.md) for boundaries, artifact contracts, and the synthetic-data privacy decision.

## Responsible use and limitations

- CICIDS2017 is an older, controlled lab benchmark. Traffic, prevalence, devices, and attack behavior differ from contemporary production networks.
- The random split likely benefits from related flows; the Friday stress test exposes severe temporal generalization failure.
- Rare families are grouped into `Other` and have too little support for reliable conclusions.
- At the Friday threshold, recall of 8.48% means the temporal test missed 91.52% of malicious flows. Do not autonomously block, attribute, or drive disciplinary decisions from this prototype.
- SHAP is a model explanation, not causality. An analyst must validate any interpretation.
- The dashboard is an offline benchmark replay, not packet capture or a live monitoring service.

## Design references

Two public projects were reviewed for high-level presentation and workflow ideas: [Mauli05/network-intrusion-detection](https://github.com/Mauli05/network-intrusion-detection) (clear project structure, end-to-end entry points, and per-flow explanations) and [LokeshS-56/Explainable-AI-Intrusion-Detection-System](https://github.com/LokeshS-56/Explainable-AI-Intrusion-Detection-System) (model comparison and record-level SHAP inspection). **No code was copied**; ThreatLens has an independently implemented pipeline, API contract, synthetic-data policy, dashboard, and temporal evaluation.

## Next steps

1. Evaluate on a recent, independently sourced dataset and real temporal captures; resolve the Friday recall collapse before deployment.
2. Reassess calibration and alert volume under realistic malicious prevalence, then define analyst feedback and retraining criteria.
3. Add drift monitoring, stronger input provenance, and a deployment threat model before any production integration.

## Repository map

```text
src/data/          Dataset loading and cleaning
src/features/      Leakage-aware preprocessing
src/model/         Splitting, training, artifacts, inference, SHAP
src/api/           FastAPI endpoints and request validation
src/dashboard/     Streamlit Overview and analyst pages
scripts/           Dataset download and screenshot capture
artifacts/         Lean committed model bundle
reports/           Metrics, model card, figures, synthetic demo flows
docs/              Architecture, evaluation, model card, screenshots
notebooks/         Small report-only EDA notebook
tests/              Data, artifact, inference, API, and dashboard contracts
```

## Data citation and license

The code is licensed under the [MIT License](LICENSE). CICIDS2017 is a separate research dataset; it is not redistributed here. The downloader uses the [Hugging Face CICIDS2017 mirror](https://huggingface.co/datasets/bencorn/CICIDS2017) as a convenience source and checks the expected archive SHA-256 `c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928`. See the [official CICIDS2017 dataset page](https://www.unb.ca/cic/datasets/ids-2017.html) and cite:

> Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani. “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.” *ICISSP*, 2018.
