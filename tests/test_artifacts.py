"""Artifact and demo-data contract tests using a tiny synthetic bundle."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.features.pipeline import FlowPreprocessor
from src.model.artifacts import (
    REQUIRED_METADATA_KEYS,
    ArtifactMismatchError,
    load_artifact_bundle,
    save_artifact_bundle,
    validate_metadata,
)
from src.model.demo_data import generate_demo_flows


def _tiny_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Flow Duration": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "Packet Length": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "constant": [1.0] * 6,
        }
    )


def _tiny_bundle():
    features = _tiny_frame()
    preprocessor = FlowPreprocessor().fit(features)
    matrix = preprocessor.transform(features)
    binary = xgb.XGBClassifier(n_estimators=2, max_depth=2, n_jobs=1)
    binary.fit(matrix, np.array([0, 0, 0, 1, 1, 1]))
    multiclass = xgb.XGBClassifier(n_estimators=2, max_depth=2, n_jobs=1)
    multiclass.fit(matrix, np.array([0, 0, 1, 1, 2, 2]))
    metadata = {
        "artifact_version": 1,
        "model_version": "test-version",
        "created_at": "2026-12-11T00:00:00Z",
        "feature_names": preprocessor.feature_names_,
        "median_fill_values": preprocessor.median_fill_values_,
        "attack_families": ["BENIGN", "DDoS", "DoS"],
        "operating_threshold": 0.42,
        "target_recall": 0.95,
        "seed": 42,
        "training_dataset": "CICIDS2017",
    }
    return binary, multiclass, preprocessor, metadata


def test_save_and_load_artifact_bundle_roundtrip(tmp_path):
    binary, multiclass, preprocessor, metadata = _tiny_bundle()

    save_artifact_bundle(binary, multiclass, preprocessor, metadata, tmp_path)
    loaded = load_artifact_bundle(tmp_path)

    assert loaded.preprocessor.feature_names_ == metadata["feature_names"]
    assert loaded.metadata["operating_threshold"] == 0.42
    assert set(REQUIRED_METADATA_KEYS) <= set(loaded.metadata)
    assert (tmp_path / "model_binary.ubj").exists()
    assert (tmp_path / "model_multiclass.ubj").exists()


def test_metadata_requires_all_contract_keys():
    _, _, preprocessor, metadata = _tiny_bundle()
    del metadata["operating_threshold"]

    with pytest.raises(ArtifactMismatchError, match="operating_threshold"):
        validate_metadata(metadata, preprocessor)


def test_feature_order_mismatch_fails_loudly(tmp_path):
    binary, multiclass, preprocessor, metadata = _tiny_bundle()
    save_artifact_bundle(binary, multiclass, preprocessor, metadata, tmp_path)

    metadata["feature_names"] = list(reversed(metadata["feature_names"]))
    with pytest.raises(ArtifactMismatchError, match="feature order"):
        validate_metadata(metadata, preprocessor)
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ArtifactMismatchError, match="feature order"):
        load_artifact_bundle(tmp_path)


class _StubDetector:
    def score_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        n = len(frame)
        families = ["DDoS", "BENIGN", "Other"]
        return pd.DataFrame(
            {
                "probability": np.linspace(0.05, 0.95, n),
                "attack_family": [families[index % len(families)] for index in range(n)],
                "attack_family_confidence": np.linspace(0.5, 1.0, n),
            },
            index=frame.index,
        )


def test_demo_flows_have_contract_columns_and_no_source_day(tmp_path):
    quantiles = {
        "BENIGN": {"Flow Duration": [1.0, 2.0, 3.0], "Packet Length": [10.0, 11.0, 12.0]},
        "DDoS": {"Flow Duration": [2.0, 4.0, 6.0], "Packet Length": [12.0, 14.0, 16.0]},
    }
    output = tmp_path / "demo_flows.parquet"

    frame = generate_demo_flows(
        12,
        _StubDetector(),
        output,
        quantiles=quantiles,
        feature_columns=["Flow Duration", "Packet Length"],
        threshold=0.5,
        seed=42,
    )

    assert output.exists()
    assert len(frame) == 12
    assert "source_day" not in frame.columns
    required = {
        "flow_id",
        "probability",
        "label",
        "risk_score",
        "severity",
        "attack_family",
        "attack_family_confidence",
        "mitre_technique_id",
    }
    assert required <= set(frame.columns)
    assert frame["flow_id"].is_unique
    assert frame["severity"].isin({"high", "medium", "low", "none"}).all()
    assert frame["probability"].between(0, 1).all()
    assert (frame["risk_score"] >= 0).all()


def test_saved_metadata_is_json_serialisable(tmp_path):
    binary, multiclass, preprocessor, metadata = _tiny_bundle()
    save_artifact_bundle(binary, multiclass, preprocessor, metadata, tmp_path)

    loaded = json.loads((tmp_path / "model_metadata.json").read_text(encoding="utf-8"))

    assert loaded["seed"] == 42


def test_unsupported_artifact_version_fails_on_load(tmp_path):
    binary, multiclass, preprocessor, metadata = _tiny_bundle()
    save_artifact_bundle(binary, multiclass, preprocessor, metadata, tmp_path)

    metadata["artifact_version"] = 999
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ArtifactMismatchError, match="artifact_version"):
        load_artifact_bundle(tmp_path)
