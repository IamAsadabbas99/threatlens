"""Project-wide paths and constants.

Every script resolves paths from this module so behaviour is identical
whether ThreatLens is started from the repository root, a Docker image, or
a test runner.
"""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_CSV_DIR = RAW_DATA_DIR / "MachineLearningCVE"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = ROOT_DIR / "docs"

MODEL_BINARY_PATH = ARTIFACTS_DIR / "model_binary.ubj"
MODEL_MULTICLASS_PATH = ARTIFACTS_DIR / "model_multiclass.ubj"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"
DATA_QUALITY_PATH = REPORTS_DIR / "data_quality.json"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
MODEL_CARD_PATH = REPORTS_DIR / "model_card.md"
DEMO_FLOWS_PATH = REPORTS_DIR / "demo_flows.parquet"

RANDOM_STATE = 42
MAX_MODEL_ROWS = 600_000
TARGET_RECALL = 0.95
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
TEMPORAL_TRAIN_ROWS = 500_000
TEMPORAL_VALIDATION_ROWS = 100_000
TEMPORAL_TEST_ROWS = 150_000
DEMO_FLOW_COUNT = 500

ARTIFACT_VERSION = 1
DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_CORS_ORIGINS = (
    "http://localhost:8501",
    "http://127.0.0.1:8501",
)

DATASET_CITATION = (
    "Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani, "
    '"Toward Generating a New Intrusion Detection Dataset and Intrusion '
    'Traffic Characterization", ICISSP 2018.'
)
