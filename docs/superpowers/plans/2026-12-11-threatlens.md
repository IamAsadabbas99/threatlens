# ThreatLens Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and publish ThreatLens, a tested, explainable CICIDS2017 threat-detection product with a real XGBoost model, FastAPI inference, a four-page Streamlit SOC dashboard, Docker packaging, CI, and a portfolio README.

**Architecture:** A reproducible Python training pipeline cleans and samples CICIDS2017, trains Logistic Regression/Random Forest/XGBoost, selects an operating threshold for ≥0.95 recall, and exports lean artifacts plus reports. FastAPI loads the artifacts for prediction/SHAP; Streamlit reads real metrics and calls the API for live explanations. Docker Compose runs both services. GitHub Actions validates tests and container builds.

**Tech Stack:** Python 3.11, pandas, NumPy, scikit-learn, XGBoost, SHAP, FastAPI, Pydantic v2, Streamlit, Plotly, Docker Compose, pytest, Ruff, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-11-ai-threat-detection-dashboard-design.md`

## Global Constraints

- Author: **Asad Abbas**.
- Project name: **ThreatLens**.
- Python 3.11; CPU only; Windows development environment.
- Random seed: **42**.
- Raw dataset: 2,830,743 rows, 79 columns; local path `data/raw/MachineLearningCVE/`; never commit it.
- Modelling sample cap: **600,000** flows; primary split **70/15/15**.
- Recall target: **0.95** at a validation-selected threshold.
- Attack families: `BENIGN`, `Bot`, `Brute Force`, `DDoS`, `DoS`, `Other`, `PortScan`, `Web Attack`.
- Binary model is authoritative for malicious/benign; multiclass only supplies triage context.
- Risk score = `round(probability * 100, 1)`; severity = high ≥0.85, medium ≥0.60, low ≥ operating threshold, none when benign.
- SHAP values are log-odds; never claim they sum to the probability.
- Demo flows committed to the repo must be clearly labelled synthetic/perturbed, not raw CICIDS rows.
- No secrets, raw dataset, or real held-out rows committed.
- Docker is unavailable locally; container files are authored here and verified in GitHub Actions.
- All dependencies pinned; all tests pass without the raw dataset.
- Dark, restrained analyst-console UI; no neon clichés; colour never the only severity signal.

## Review Focus

- A request with missing, unexpected, non-numeric, NaN, or infinite features must return a safe 422 — never a 500 or a silent prediction.
- A clean clone without `data/raw` must pass tests, render Overview/Alerts from committed artifacts, and give a clear API-unavailable state in Flow Inspector.
- A multiclass prediction of `BENIGN` when the binary model says malicious must return `Unclassified`, never contradictory output.
- Rare or absent attack families must not crash training, charts, filters, or SHAP rendering; support is reported honestly.
- A model/artifact mismatch (wrong feature order or missing file) must fail loudly at startup, not produce plausible-looking nonsense.

---

### Task 1: Repository foundations, configuration, taxonomy, and Git

**Files:**
- Create: `.gitignore`, `.dockerignore`, `.env.example`, `LICENSE`, `pyproject.toml`
- Create: `requirements/base.txt`, `requirements/api.txt`, `requirements/dashboard.txt`, `requirements/train.txt`, `requirements-dev.txt`
- Create: `src/__init__.py`, `src/config.py`, `src/taxonomy.py`
- Create: `tests/__init__.py`, `tests/test_taxonomy.py`
- Create: `README.md` (initial placeholder replaced in Task 11)
- Modify: `docs/superpowers/specs/2026-12-11-ai-threat-detection-dashboard-design.md` if paths drift

**Interfaces:**
- Produces: `src.config`: `ROOT_DIR`, `DATA_DIR`, `RAW_DATA_DIR`, `ARTIFACTS_DIR`, `REPORTS_DIR`, `FIGURES_DIR`, `DEMO_FLOWS_PATH`, `METRICS_PATH`, `MODEL_METADATA_PATH`, `RANDOM_STATE=42`, `MAX_MODEL_ROWS=600_000`, `TARGET_RECALL=0.95`.
- Produces: `src.taxonomy.normalise_label(raw: str) -> str`, `attack_family(raw: str) -> str`, `severity_for(probability: float, threshold: float) -> str`, `risk_score(probability: float) -> float`, `mitre_for(family: str) -> dict[str, str] | None`, `ATTACK_FAMILIES: tuple[str, ...]`.
- Produces: pinned dependency files; venv strategy; MIT licence owned by Asad Abbas; ignore rules for raw data, models generated locally, caches.

- [ ] **Step 1: Create the repository skeleton and initialise Git**

Run `git init`, set local `user.name "Asad Abbas"` and `user.email "asadabbas34402@gmail.com"`. Add `.gitignore` covering `.venv/`, `data/raw/`, `data/processed/`, `reports/evaluation_sample.parquet`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.streamlit/secrets.toml`, `.env`. Add `.dockerignore` covering the same plus `.git`, notebooks, tests, docs/screenshots.

- [ ] **Step 2: Write the failing taxonomy tests**

```python
def test_web_attack_mojibake_normalises_to_one_family():
    assert attack_family("Web Attack � XSS") == "Web Attack"
    assert attack_family("Web Attack - Brute Force") == "Web Attack"

def test_rare_labels_map_to_other():
    assert attack_family("Heartbleed") == "Other"
    assert attack_family("Infiltration") == "Other"

def test_binary_and_severity_contract():
    assert severity_for(0.90, 0.10) == "high"
    assert severity_for(0.70, 0.10) == "medium"
    assert severity_for(0.30, 0.10) == "low"
    assert severity_for(0.05, 0.10) == "none"
    assert risk_score(0.9312) == 93.1

def test_mitre_mapping_is_structured_and_other_is_null():
    ddos = mitre_for("DDoS")
    assert ddos["technique_id"] == "T1498"
    assert ddos["url"].startswith("https://attack.mitre.org/")
    assert mitre_for("Other") is None
    assert mitre_for("BENIGN") is None
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `python -m pytest tests/test_taxonomy.py -v`
Expected: FAIL because `src.taxonomy` does not exist.

- [ ] **Step 4: Implement configuration and taxonomy**

Populate `src/config.py` with pathlib constants and numeric constants above. Implement `src/taxonomy.py` with a lowercase canonical map for all 15 raw labels, Web Attack prefix handling, the eight families, MITRE mappings, and risk/severity helpers. Use an explicit `ValueError` for unknown labels. Definition of done: all taxonomy tests pass.

- [ ] **Step 5: Create pinned dependency files and verify installation**

Use compatible pins:

```text
base: numpy==1.26.4 pandas==2.2.3 scipy==1.14.1 joblib==1.4.2 pyarrow==18.1.0
api: fastapi==0.115.6 uvicorn[standard]==0.34.0 pydantic==2.10.4 xgboost==2.1.3 shap==0.46.0
dashboard: streamlit==1.41.1 plotly==5.24.1 requests==2.32.3
train: scikit-learn==1.5.2 matplotlib==3.9.3
dev: pytest==8.3.4 httpx==0.28.1 ruff==0.8.4
```

Create `.venv` with Python 3.11, install `requirements-dev.txt`, and record the exact `pip freeze` in a comment in `requirements-dev.txt` only if resolutions differ. Configure `pyproject.toml` for Ruff (line length 100, target py311) and pytest (`testpaths=["tests"]`).

- [ ] **Step 6: Commit the foundation**

```bash
git add .gitignore .dockerignore .env.example LICENSE pyproject.toml requirements requirements-dev.txt src tests docs
git commit -m "chore: scaffold ThreatLens foundations"
```

---

### Task 2: Dataset acquisition and cleaning

**Files:**
- Create: `scripts/download_data.py`
- Create: `src/data/__init__.py`, `src/data/loader.py`, `src/data/cleaner.py`
- Create: `tests/test_cleaner.py`, `tests/test_loader.py`
- Create: `data/README.md`

**Interfaces:**
- Consumes: `src.taxonomy.attack_family`, `src.config.RAW_DATA_DIR`.
- Produces: `src.data.loader.load_raw_dataset(data_dir: Path) -> pandas.DataFrame`; adds `source_day` and strips column whitespace.
- Produces: `src.data.cleaner.CleanedDataset(frame: pd.DataFrame, feature_columns: list[str], stats: dict[str, Any])`; `clean_dataset(raw: pd.DataFrame) -> CleanedDataset`.
- `CleanedDataset.frame` includes normalised `Label`, `AttackFamily`, `is_malicious` (int), and `source_day`; feature columns exclude those four.
- Cleaning removes exact duplicate rows, replaces infinities with NaNs, records all counts, and does not resample or split.

- [ ] **Step 1: Write failing loader/cleaner tests using a tiny synthetic frame**

Tests must assert:
- duplicate rows are removed and counted;
- `Web Attack � XSS` and `Infiltration` map into the correct families;
- `is_malicious` is `0` only for `BENIGN`;
- `+inf`/`-inf` are replaced with `NaN` and counted;
- `feature_columns` excludes label/family/day columns;
- loading a directory with no CSV raises a clear `FileNotFoundError` naming the expected path.

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m pytest tests/test_cleaner.py tests/test_loader.py -v`
Expected: collection errors because the modules do not exist.

- [ ] **Step 3: Implement download, loader, and cleaner**

`scripts/download_data.py` downloads the verified mirror to `data/raw/MachineLearningCSV.zip`, verifies SHA-256 `c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928`, extracts safely, and prints citation/provenance. It must support `--skip-download` when the archive already exists and `--force` explicitly.

Loader: read all CSVs, strip headers, add `source_day` parsed from filename, convert numeric columns to `float32`, label column to string. Cleaner: normalize labels, drop duplicates (excluding `source_day`), count inf replacement and rows with label issues, build family/binary targets, and return the immutable stats dict for reports.

- [ ] **Step 4: Run tests and a local data smoke check**

Run: `python -m pytest tests/test_cleaner.py tests/test_loader.py -v` then a short Python snippet that loads 2 files and prints row/family counts. Expected: tests PASS; real data loads without a memory error.

- [ ] **Step 5: Commit**

```bash
git add scripts/download_data.py src/data tests/test_cleaner.py tests/test_loader.py data/README.md
git commit -m "feat: add CICIDS2017 download and cleaning pipeline"
```

---

### Task 3: Feature preprocessing and deterministic splits

**Files:**
- Create: `src/features/__init__.py`, `src/features/pipeline.py`
- Create: `src/model/__init__.py`, `src/model/split.py`
- Create: `tests/test_pipeline.py`, `tests/test_split.py`

**Interfaces:**
- Produces: `FlowPreprocessor.fit(frame: pd.DataFrame) -> FlowPreprocessor`; `.transform(frame: pd.DataFrame) -> np.ndarray` (float32); `.fit_transform`; attributes `feature_names_`, `median_fill_values_`, `dropped_constant_columns_`, `dropped_duplicate_columns_`.
- `fit` drops constant/all-NaN/exact-duplicate feature columns, stores training medians, and preserves feature order. `transform` raises `ValueError` listing missing features; extra columns are ignored.
- Produces: `DatasetSplit(train, validation, test)` dataclass; `stratified_sample(frame, max_rows, seed=42) -> DataFrame`; `split_train_validation_test(frame, seed=42) -> DatasetSplit`; `temporal_split(frame, max_rows, seed=42) -> TemporalSplit` with 500k Mon–Thu train, 100k Mon–Thu validation, 150k Friday test.
- Splits stratify on `AttackFamily` for primary; temporal uses binary stratification for Friday.

- [ ] **Step 1: Write failing tests**

```python
def test_preprocessor_drops_constant_and_duplicate_columns():
    # frame with a constant column and an exact duplicate
    assert "constant" not in preprocessor.feature_names_
    assert len(preprocessor.dropped_duplicate_columns_) == 1

def test_transform_rejects_missing_required_feature():
    with pytest.raises(ValueError, match="missing"):
        preprocessor.transform(frame.drop(columns=["Flow Duration"]))

def test_split_is_deterministic_and_sized():
    split = split_train_validation_test(frame, seed=42)
    assert len(split.train) + len(split.validation) + len(split.test) == len(frame)
    assert split.train["Source"].tolist() == split_again.train["Source"].tolist()

def test_temporal_split_never_puts_friday_in_training():
    assert set(split.train["source_day"]) <= {"Monday", "Tuesday", "Wednesday", "Thursday"}
    assert set(split.validation["source_day"]) <= {"Monday", "Tuesday", "Wednesday", "Thursday"}
    assert set(split.test["source_day"]) == {"Friday"}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m pytest tests/test_pipeline.py tests/test_split.py -v`

- [ ] **Step 3: Implement the preprocessor and split functions**

Use pandas and NumPy only. Duplicate-column detection must compare hashes then `.equals()` to avoid false positives. Store medians as a serialisable dict. Implement nearest-safe stratified sampling for rare classes; if a class has one row, keep it in training.

- [ ] **Step 4: Verify tests, then commit**

Run: `python -m pytest tests/test_pipeline.py tests/test_split.py -v`
Expected: PASS.

```bash
git add src/features src/model tests/test_pipeline.py tests/test_split.py
git commit -m "feat: add leakage-safe preprocessing and splitting"
```

---

### Task 4: Evaluation and threshold utilities

**Files:**
- Create: `src/model/evaluate.py`
- Create: `tests/test_evaluate.py`

**Interfaces:**
- Produces: `binary_metrics(y_true, probabilities, threshold=0.5) -> dict` with accuracy, precision, recall, f1, macro_f1, roc_auc, pr_auc, confusion_matrix, support, predicted_positive, false_positives.
- Produces: `select_threshold(y_true, probabilities, target_recall=0.95) -> float`: highest threshold meeting target recall; return 0.0 if none.
- Produces: `multiclass_metrics(y_true, probabilities, class_names) -> dict`.
- Produces: `save_evaluation_figures(metrics, figures_dir) -> list[Path]` for confusion matrix, ROC, and PR curves using matplotlib.
- Produces: `summarise_models(rows) -> pandas.DataFrame`.

- [ ] **Step 1: Write failing tests**

Test a perfect classifier, a known confusion matrix, non-finite guard, threshold behaviour where a lower threshold is required for recall, threshold returns 0.0 when impossible, multiclass per-class support, and figure files are created in `tmp_path`.

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest tests/test_evaluate.py -v`

- [ ] **Step 3: Implement metrics and plots**

Use scikit-learn metrics with `zero_division=0`. Store plain Python types so the report is JSON-serialisable. Do not use seaborn. Ensure plots close figures.

- [ ] **Step 4: Verify and commit**

Run: `python -m pytest tests/test_evaluate.py -v`

```bash
git add src/model/evaluate.py tests/test_evaluate.py
git commit -m "feat: add model evaluation and threshold selection"
```

---

### Task 5: Training pipeline, artifacts, metrics, model card, demo data

**Files:**
- Create: `src/model/train.py`, `src/model/artifacts.py`, `src/model/demo_data.py`
- Create: `tests/test_artifacts.py`
- Create: `reports/.gitkeep`, `artifacts/.gitkeep`
- Generated: `artifacts/model_binary.ubj`, `artifacts/model_multiclass.ubj`, `artifacts/preprocessor.joblib`, `artifacts/model_metadata.json`
- Generated: `reports/metrics.json`, `reports/model_comparison.csv`, `reports/data_quality.json`, `reports/model_card.md`, `reports/figures/*.png`, `reports/demo_flows.parquet`

**Interfaces:**
- Consumes: tasks 2–4, `src.config`.
- Produces: `train_models(data_dir: Path, artifacts_dir: Path, reports_dir: Path, max_rows: int = 600_000, seed: int = 42, temporal: bool = True) -> dict[str, Any]`.
- Produces CLI: `python -m src.model.train --data-dir ... --max-rows ... --no-temporal --quick`.
- Produces artifact metadata keys: `artifact_version`, `model_version`, `created_at`, `feature_names`, `median_fill_values`, `attack_families`, `operating_threshold`, `target_recall`, `seed`, `training_dataset`.
- Produces metrics keys: `dataset`, `split`, `models`, `multiclass`, `temporal_stress_test`, `curves`, `confusion_matrices`, `attack_distribution`, `latency_ms`, `generated_at`.
- Produces `generate_demo_flows(n, detector_like, output_path)` from aggregate class quantiles only; never copy raw rows.

- [ ] **Step 1: Write failing artifact-contract tests**

Test that metadata contains the required keys, feature order matches the saved preprocessor, `demo_flows` has prediction/severity/MITRE columns and no `source_day`, and a metadata/preprocessor feature-order mismatch raises a dedicated `ArtifactMismatchError` on load. These tests may use a tiny synthetic artifact bundle, not the real trained model.

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest tests/test_artifacts.py -v`

- [ ] **Step 3: Implement training and artifact export**

Orchestrate:
1. Load and clean all CSVs; write data quality stats.
2. Stratified sample to `max_rows`; split 70/15/15.
3. Fit preprocessor on training features.
4. Train LogisticRegression (scaled, balanced), RandomForest (balanced_subsample), XGBoost binary (`hist`, `scale_pos_weight`, fixed params). Evaluate at 0.5.
5. Select XGBoost operating threshold on validation for target recall 0.95; evaluate test at that threshold.
6. Train XGBoost multiclass with balanced sample weights; evaluate test.
7. Optional temporal experiment exactly per the spec, including independent preprocessing and threshold.
8. Save `model_binary.ubj`, `model_multiclass.ubj`, preprocessor, metadata, metrics, comparison CSV, figures, and generated model-card markdown.
9. Generate 500 synthetic demo flows from aggregate per-family quantiles; score/filter them with the trained detector; save parquet with feature columns plus `flow_id`, `probability`, `label`, `risk_score`, `severity`, `attack_family`, `attack_family_confidence`, `mitre_tactic`, `mitre_technique_id`.

All scalar metrics must be JSON-safe. Model version can be `2026.12.11-<8-char artifact hash>`.

- [ ] **Step 4: Test a quick training run**

Run: `python -m pytest tests/test_artifacts.py -v` then `python -m src.model.train --max-rows 20000 --no-temporal --quick`.
Expected: artifacts/reports generated; quick test metrics above 0.9 recall are not required.

- [ ] **Step 5: Run the full production training and record results**

Run `python -m src.model.train` (600k sample, temporal experiment). Expected: report files exist; operating threshold meets or documents the 0.95 recall target; demo parquet readable; no raw rows are written to committed paths.

- [ ] **Step 6: Commit generated lean artifacts and reports**

```bash
git add artifacts reports src/model tests/test_artifacts.py
git commit -m "feat: train and export threat detection model artifacts"
```

---

### Task 6: Inference and SHAP service

**Files:**
- Create: `src/model/inference.py`
- Create: `tests/test_inference.py`

**Interfaces:**
- Produces: `ArtifactMismatchError(Exception)`, `FeatureValidationError(ValueError)` with `missing` and `unexpected` lists.
- Produces: `class ThreatDetector` with `.load(artifacts_dir: Path) -> ThreatDetector`, `.predict(features: Mapping[str, float]) -> dict`, `.explain(features: Mapping[str, float]) -> dict`.
- Prediction keys exactly match the API contract in the spec. Explanation adds `output_space`, `base_value`, and `contributions` (top 10).
- `.predict` rejects non-finite values, missing features, and unexpected features.

- [ ] **Step 1: Write failing inference tests**

Use the real trained artifacts from Task 5 (skip with a clear message if absent). Test:
- a demo flow predicts a label/probability in `[0, 1]` and a valid severity;
- unknown/missing/non-finite features raise `FeatureValidationError` with useful fields;
- a malicious prediction with multiclass `BENIGN` returns `Unclassified` (construct the detector with a stub multiclass model);
- explanation has `output_space == "log_odds"`, ten or fewer contributions, and a finite base value.

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest tests/test_inference.py -v`

- [ ] **Step 3: Implement artifact loading, prediction, and explanation**

Verify feature order and metadata version on load. Create the SHAP `TreeExplainer` lazily with `model_output="raw"` and cache it. Ensure base value extraction handles scalar/array outputs. Do not import FastAPI or Streamlit in this module.

- [ ] **Step 4: Verify and commit**

Run: `python -m pytest tests/test_inference.py -v`

```bash
git add src/model/inference.py tests/test_inference.py
git commit -m "feat: add explainable model inference service"
```

---

### Task 7: FastAPI service

**Files:**
- Create: `src/api/__init__.py`, `src/api/main.py`, `src/api/schemas.py`
- Create: `tests/test_api.py`
- Modify: `src/config.py` with CORS/model path settings

**Interfaces:**
- Produces: `create_app(detector: ThreatDetector | None = None) -> FastAPI`, module-level `app`.
- Endpoints: `GET /health`, `GET /model-info`, `POST /predict`, `POST /explain`.
- Request: `{"features": {feature_name: number, ...}}`; response matches spec prediction contract.
- Tests use a fake detector; no real model needed.

- [ ] **Step 1: Write failing API tests**

Use FastAPI `TestClient`. Assert:
- health returns `status="ok"`, `model_loaded=true` with fake detector;
- valid predict returns all contract keys, threshold, and risk score;
- valid explain returns `output_space="log_odds"`;
- missing/unknown/non-finite/oversized features return 422 with a concise error and no traceback;
- detector failure returns a 500 with generic detail while logging the exception;
- CORS preflight from `http://localhost:8501` succeeds, while an unconfigured origin does not get allow-origin.

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest tests/test_api.py -v`

- [ ] **Step 3: Implement schemas, app factory, dependencies, and logging**

Use Pydantic v2 with `extra="forbid"`, `features` limited to 1–200 entries, finite numeric values, and HTTP 422 for feature validation. Add request-ID middleware and a structured JSON logger. Use lifespan loading when no detector is injected. Configure CORS from env, default local dashboard origins. Keep error messages free of payload contents.

- [ ] **Step 4: Verify API against real artifacts**

Start `uvicorn src.api.main:app --port 8000`, call `/health` and `/predict` with a demo-flow feature map. Confirm p50 inference under 200 ms locally. Stop the server.

- [ ] **Step 5: Commit**

```bash
git add src/api src/config.py tests/test_api.py
git commit -m "feat: add FastAPI prediction and explanation endpoints"
```

---

### Task 8: Dashboard foundation and Overview

**Files:**
- Create: `.streamlit/config.toml`
- Create: `src/dashboard/__init__.py`, `theme.py`, `data.py`, `components.py`, `api_client.py`, `app.py`
- Create: `tests/test_dashboard_data.py`

**Interfaces:**
- Produces: `filter_alerts(frame, families, severities, min_risk, destination_port) -> DataFrame`.
- Produces: `load_metrics(path)`, `load_demo_flows(path)`; data loaders are cached in Streamlit only.
- Produces: `ApiClient(base_url, timeout=5.0)` with `.health()`, `.predict(features)`, `.explain(features)`, raising `ApiError`.
- Produces: reusable `apply_theme()`, `page_header()`, `metric_cards()`, `severity_badge()`, `demo_warning()`, `footer()`.
- Overview renders dataset/model KPIs, comparison table, confusion matrix, ROC, PR, attack distribution, and temporal stress-test callout.

- [ ] **Step 1: Write failing dashboard data/client tests**

Test filter combinations, min-risk boundary, empty result, unknown family, API error mapping (mock `requests`), and missing metrics file raising a friendly `DashboardDataError`.

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest tests/test_dashboard_data.py -v`

- [ ] **Step 3: Implement shared dashboard modules**

Use Plotly for charts and HTML/CSS for cards/badges. `load_metrics` and `load_demo_flows` must not import Streamlit at module level so tests run headless. Validate required columns on load. Use a single theme palette and accessible labels.

- [ ] **Step 4: Implement Overview page and manually verify**

Run `streamlit run src/dashboard/app.py`; open at `http://localhost:8501`. Expected: header, KPIs, comparison table, three charts, temporal callout, author footer; no traceback with API running or stopped.

- [ ] **Step 5: Commit**

```bash
git add .streamlit src/dashboard tests/test_dashboard_data.py
git commit -m "feat: add dashboard foundation and overview"
```

---

### Task 9: Alerts, Flow Inspector, and Model Card pages

**Files:**
- Create: `src/dashboard/pages/1_Alerts.py`, `src/dashboard/pages/2_Flow_Inspector.py`, `src/dashboard/pages/3_Model_Card.py`

**Interfaces:**
- Consumes: dashboard modules from Task 8 and `ThreatDetector` API contract.
- Alerts filters by family/severity/min risk/destination port, sorts by risk descending, shows synthetic-data warning and a downloadable CSV.
- Flow Inspector sends the selected flow's feature mapping to `POST /explain`, renders top-5 SHAP bars and a raw feature table; shows precomputed prediction if API is down.
- Model Card renders `reports/model_card.md`, dataset provenance, intended use, metrics, limitations, ethics, and citations.

- [ ] **Step 1: Implement Alerts**

Use a stable table with risk/severity badges via column config or HTML. Provide empty-state text when filters match nothing. Ensure port filter handles integers and unknown values. Add a "Benchmark replay · synthetic flows" label above the table.

- [ ] **Step 2: Implement Flow Inspector**

Selection list shows `flow_id`, predicted family, and risk. On explain, display probability, threshold, severity, MITRE, base log-odds, and a signed top-5 contributions chart. Show an explicit note: "SHAP values are in log-odds and do not sum to the probability." Catch `ApiError` and display a retry hint.

- [ ] **Step 3: Implement Model Card**

Read generated markdown; if missing, show a concise built-in fallback derived from metrics. Include the CICIDS2017 citation and author.

- [ ] **Step 4: Manual browser verification of all pages**

Run API and dashboard. Visit `/`, `/Alerts`, `/Flow_Inspector`, `/Model_Card`. Expected: no exceptions; filters work; explanation loads; missing-API state is informative.

- [ ] **Step 5: Commit**

```bash
git add src/dashboard/pages
git commit -m "feat: add alerts, inspector, and model card pages"
```

---

### Task 10: Docker, CI, and linting

**Files:**
- Create: `docker/Dockerfile.api`, `docker/Dockerfile.dashboard`, `docker-compose.yml`
- Create: `.github/workflows/ci.yml`, `.github/dependabot.yml`
- Create: `tests/test_artifact_contract.py`
- Modify: `.dockerignore`, `.gitignore`

**Interfaces:**
- Compose services: `api` on 8000, `dashboard` on 8501 with `THREATLENS_API_URL=http://api:8000`, healthchecks, dependency on healthy API.
- API image non-root; installs `libgomp1` for XGBoost; only `src/`, `artifacts/`, requirements.
- Dashboard image non-root; copies dashboard source, `reports/`, `.streamlit/`.
- CI: Ruff format/check, pytest on Python 3.11, Docker image builds. No raw data or secrets.

- [ ] **Step 1: Write artifact-contract test**

Assert `metrics.json`, `model_metadata.json`, `demo_flows.parquet`, and both model files exist; metadata feature names equal preprocessor feature names; demo flows contain no raw identifiers; all expected metrics keys exist. Test skips clearly if artifacts are absent only in contributor environments, but CI must have them committed.

- [ ] **Step 2: Add Dockerfiles and Compose**

Use `python:3.11-slim`, create UID/GID 10001, install OS dependencies, copy only required files, set `PYTHONUNBUFFERED=1`, `PYTHONPATH=/app`. API command: `uvicorn src.api.main:app --host 0.0.0.0 --port 8000`. Dashboard command: `streamlit run src/dashboard/app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true`. Healthcheck commands use Python stdlib.

- [ ] **Step 3: Add CI and Dependabot**

Workflow on push/PR:
- `quality` job: checkout, setup Python 3.11 with pip cache, install `requirements-dev.txt`, `ruff format --check .`, `ruff check .`, `pytest -q --disable-warnings --maxfail=1`.
- `containers` job: build API and dashboard images with `docker/build-push-action` (no push).
Pin action versions to major stable tags. Dependabot weekly for pip and GitHub Actions.

- [ ] **Step 4: Validate YAML and local commands**

Run `python -c "import yaml; ..."` if PyYAML is present or add it to dev requirements; verify Compose file shape. Run full `pytest` and Ruff locally. Note in the README that Docker execution is verified in CI because Docker is unavailable locally.

- [ ] **Step 5: Commit**

```bash
git add docker docker-compose.yml .github .dockerignore tests/test_artifact_contract.py requirements-dev.txt
git commit -m "build: add Docker packaging and CI"
```

---

### Task 11: README, architecture, model card, screenshots, and portfolio polish

**Files:**
- Replace: `README.md`
- Create: `docs/architecture.md`, `docs/evaluation.md`, `docs/model-card.md`, `docs/screenshots/`
- Create: `scripts/capture_screenshots.ps1` or `scripts/capture_screenshots.py`
- Generated: `docs/screenshots/overview.png`, `alerts.png`, `flow-inspector.png`, `model-card.png`
- Create: `notebooks/01_eda.ipynb`
- Modify: `LICENSE` if needed

**Interfaces:**
- README contains: one-line pitch, author, badges, screenshot, architecture Mermaid, dataset provenance, quick start, training, Docker, API examples, real results table, temporal stress-test result, limitations, what I'd do next, project structure, citation, licence.
- Model card contains intended use, out-of-scope use, data, model, evaluation, limitations, ethics, maintenance.
- Screenshots show actual rendered pages, not mockups.

- [ ] **Step 1: Generate screenshots**

Start API and dashboard; capture all four pages at 1440×1000 using Edge headless, Playwright, or Streamlit AppTest screenshots. Verify images are legible and contain the ThreatLens header.

- [ ] **Step 2: Write portfolio documentation**

Use the actual metrics. Do not invent a live URL. Include a clear "Live demo" section with local/Docker instructions and a placeholder only if hosting is unavailable. Add a "Deployment" section for Streamlit Community Cloud + a hosted API, plus Docker/ghcr options. Add "Design influences" naming reviewed projects and stating no code was copied.

- [ ] **Step 3: Add EDA notebook**

Create a small, executed notebook that loads `reports/data_quality.json` and displays class balance, duplicate/inf summary, and the final model comparison. Keep outputs small. If execution is unreliable, ship code-only with a note; scripts remain authoritative.

- [ ] **Step 4: Run the final verification suite**

Run:
```bash
python -m pytest -q
ruff check .
ruff format --check .
python -m src.model.train --help
```
Verify metrics in README match `reports/metrics.json`, every acceptance criterion in the spec is traceable, and no raw dataset is staged by `git status`.

- [ ] **Step 5: Commit**

```bash
git add README.md docs notebooks scripts LICENSE
git commit -m "docs: add portfolio README, model card, and screenshots"
```

---

### Task 12: Publish to GitHub and verify deployment

**Files:**
- Create: `.github/workflows/publish-images.yml` (GHCR images, optional Pages site)
- Modify: README links after repository URL is known
- Git remote configuration

**Interfaces:**
- GitHub account: `IamAsadabbas99` (verified Git Credential Manager account).
- Repository target: `threatlens` (confirm availability; fall back to `ai-threat-detection-dashboard`).
- Produce public repository with all commits, green CI, and optionally published GHCR images.
- No secrets in Git history.

- [ ] **Step 1: Pre-flight scan**

Run `git status --ignored`, check tracked files for `data/raw`, `.env`, `.venv`, API keys, and large files over 25 MB. Verify SMALL model artifacts only. Run `git log --stat` and scan for secrets with a simple grep.

- [ ] **Step 2: Create the GitHub repository using stored credentials**

Use the credential-manager token through a one-shot shell script; never print it. Create `threatlens` via GitHub API with `private=false`, `auto_init=false`, description "Explainable AI-powered network threat detection with CICIDS2017, FastAPI, Streamlit, and SHAP." If the name exists, use `ai-threat-detection-dashboard`.

- [ ] **Step 3: Push and verify CI**

Add `origin`, push `main`, poll Actions via API for the latest run, and inspect logs. Fix any lint/test/container failures. Expected: quality and container jobs green.

- [ ] **Step 4: Publish optional artifacts**

If credentials permit, add a release tag (`v1.0.0`) and publish GHCR images. If a GitHub Pages static showcase is added, enable Pages via API. Confirm the repository is public and README renders.

- [ ] **Step 5: Final report**

Provide Asad with:
- repository URL;
- green CI link;
- exact local run commands;
- Docker/Streamlit Cloud hosting instructions if a live URL is not possible without a provider login;
- known limitation: Docker was not executable on the local machine but was verified in GitHub Actions.

---

## Self-Review

**Spec coverage:** intent/goals → tasks 1–12; data pipeline → 2–3; models/evaluation → 4–5; explainability → 6; API → 7; dashboard → 8–9; packaging/CI → 10; docs/screenshots → 11; GitHub deployment → 12; security/privacy → 1, 7, 10, 12; synthetic demo licence decision → 5; temporal stress test → 3–5; author → 1, 11.

**Step scan:** Each task ends with a testable artifact and commit. Exact function signatures, test assertions, and key values are pinned. Unknowns are confined to the spec's "left to builder" list.

**Type consistency:** Metadata keys, prediction keys, filter signatures, and artifact filenames are used consistently across tasks.

**Review focus coverage:** Validation errors → task 7; clean-clone/API-down → tasks 8–9; binary/multiclass contradiction → task 6; rare-class robustness → tasks 2–5; artifact mismatch → tasks 5–6.
