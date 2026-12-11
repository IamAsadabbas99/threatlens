"""Inference contract tests backed by a tiny local XGBoost artifact bundle."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.features.pipeline import FlowPreprocessor
from src.model.artifacts import save_artifact_bundle
from src.model.inference import FeatureValidationError, ThreatDetector


@pytest.fixture()
def detector(tmp_path):
    frame = pd.DataFrame(
        {
            "Flow Duration": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "Packet Length": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        }
    )
    preprocessor = FlowPreprocessor().fit(frame)
    matrix = preprocessor.transform(frame)
    binary = xgb.XGBClassifier(n_estimators=5, max_depth=2, n_jobs=1, eval_metric="logloss")
    binary.fit(matrix, np.array([0, 0, 0, 1, 1, 1]))
    multi = xgb.XGBClassifier(
        n_estimators=5, max_depth=2, n_jobs=1, objective="multi:softprob", num_class=3
    )
    multi.fit(matrix, np.array([0, 0, 1, 1, 2, 2]))
    metadata = {
        "artifact_version": 1,
        "model_version": "test-inference",
        "created_at": "2026-12-11T00:00:00Z",
        "feature_names": preprocessor.feature_names_,
        "median_fill_values": preprocessor.median_fill_values_,
        "attack_families": ["BENIGN", "DDoS", "PortScan"],
        "operating_threshold": 0.5,
        "target_recall": 0.95,
        "seed": 42,
        "training_dataset": "synthetic-test",
    }
    save_artifact_bundle(binary, multi, preprocessor, metadata, tmp_path)
    return ThreatDetector.load(tmp_path)


def test_predict_returns_contract_and_valid_scores(detector):
    result = detector.predict({"Flow Duration": 5.5, "Packet Length": 14.5})

    assert result["label"] in {"benign", "malicious"}
    assert 0.0 <= result["probability"] <= 1.0
    assert result["operating_threshold"] == 0.5
    assert 0.0 <= result["risk_score"] <= 100.0
    assert result["severity"] in {"high", "medium", "low", "none"}
    assert result["attack_family"] in {"BENIGN", "DDoS", "PortScan", "Unclassified"}
    assert "mitre" in result


def test_unknown_missing_and_non_finite_features_are_rejected(detector):
    with pytest.raises(FeatureValidationError) as missing:
        detector.predict({"Flow Duration": 1.0})
    assert missing.value.missing == ["Packet Length"]

    with pytest.raises(FeatureValidationError) as unknown:
        detector.predict({"Flow Duration": 1.0, "Packet Length": 2.0, "extra": 3.0})
    assert unknown.value.unexpected == ["extra"]

    with pytest.raises(FeatureValidationError, match="finite"):
        detector.predict({"Flow Duration": float("inf"), "Packet Length": 2.0})


def test_prediction_does_not_allow_binary_multiclass_contradiction(detector):
    class AlwaysBenign:
        def predict_proba(self, matrix):
            return np.tile(np.array([[0.99, 0.005, 0.005]]), (len(matrix), 1))

    detector.multiclass_model = AlwaysBenign()
    detector.binary_model = type(
        "AlwaysMalicious",
        (),
        {"predict_proba": lambda self, matrix: np.tile(np.array([[0.01, 0.99]]), (len(matrix), 1))},
    )()

    result = detector.predict({"Flow Duration": 5.5, "Packet Length": 14.5})

    assert result["label"] == "malicious"
    assert result["attack_family"] == "Unclassified"
    assert result["attack_family_confidence"] is None
    assert result["mitre"] is None


def test_explain_returns_log_odds_contributions(detector):
    result = detector.explain({"Flow Duration": 5.5, "Packet Length": 14.5})

    assert result["output_space"] == "log_odds"
    assert np.isfinite(result["base_value"])
    assert len(result["contributions"]) <= 10
    assert all(
        {"feature", "value", "shap_value", "direction"} <= set(item)
        for item in result["contributions"]
    )


def test_committed_demo_flow_runs_through_real_artifacts():
    from pathlib import Path

    from src.config import ARTIFACTS_DIR, REPORTS_DIR

    demo_path = Path(REPORTS_DIR) / "demo_flows.parquet"
    if not demo_path.is_file() or not (Path(ARTIFACTS_DIR) / "model_metadata.json").is_file():
        pytest.skip("Run `python -m src.model.train` to generate real model and demo artifacts")

    detector = ThreatDetector.load(ARTIFACTS_DIR)
    metadata = detector.metadata
    row = pd.read_parquet(demo_path).iloc[0]
    features = {name: float(row[name]) for name in metadata["feature_names"]}

    prediction = detector.predict(features)
    explanation = detector.explain(features)

    assert prediction["label"] in {"benign", "malicious"}
    assert 0.0 <= prediction["probability"] <= 1.0
    assert prediction["severity"] in {"high", "medium", "low", "none"}
    assert explanation["output_space"] == "log_odds"
    assert np.isfinite(explanation["base_value"])
    assert len(explanation["contributions"]) <= 10
