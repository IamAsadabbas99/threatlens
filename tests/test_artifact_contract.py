"""Committed artifacts stay complete, aligned, and free of source-row identifiers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import ARTIFACTS_DIR, METRICS_PATH, REPORTS_DIR
from src.model.artifacts import load_artifact_bundle


def test_committed_artifacts_and_reports_match_public_contract():
    required_metrics = {
        "dataset",
        "split",
        "models",
        "multiclass",
        "temporal_stress_test",
        "curves",
        "confusion_matrices",
        "attack_distribution",
        "latency_ms",
        "generated_at",
    }
    metrics = json.loads(Path(METRICS_PATH).read_text(encoding="utf-8"))
    metadata = json.loads((Path(ARTIFACTS_DIR) / "model_metadata.json").read_text(encoding="utf-8"))
    bundle = load_artifact_bundle(ARTIFACTS_DIR)
    demo = pd.read_parquet(Path(REPORTS_DIR) / "demo_flows.parquet")

    assert required_metrics <= set(metrics)
    assert {"model_binary.ubj", "model_multiclass.ubj", "preprocessor.joblib"} <= {
        path.name for path in Path(ARTIFACTS_DIR).iterdir()
    }
    assert metadata["feature_names"] == bundle.preprocessor.feature_names_
    assert "source_day" not in demo.columns
    assert {"flow_id", "label", "probability", "risk_score", "severity", "data_source"} <= set(
        demo.columns
    )
    forbidden_identifiers = {"source ip", "destination ip", "timestamp", "src ip", "dst ip"}
    assert not forbidden_identifiers.intersection(
        str(name).strip().lower() for name in demo.columns
    )
    assert set(demo["data_source"]) == {"synthetic_aggregate_quantiles"}
