"""Versioned model artifact persistence and integrity checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import xgboost as xgb

from src.features.pipeline import FlowPreprocessor

REQUIRED_METADATA_KEYS = (
    "artifact_version",
    "model_version",
    "created_at",
    "feature_names",
    "median_fill_values",
    "attack_families",
    "operating_threshold",
    "target_recall",
    "seed",
    "training_dataset",
)


class ArtifactMismatchError(RuntimeError):
    """Raised when saved models, metadata, or preprocessing state disagree."""


@dataclass(frozen=True)
class ArtifactBundle:
    binary_model: xgb.XGBClassifier
    multiclass_model: xgb.XGBClassifier
    preprocessor: FlowPreprocessor
    metadata: dict[str, Any]


def validate_metadata(metadata: dict[str, Any], preprocessor: FlowPreprocessor) -> None:
    missing = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing:
        raise ArtifactMismatchError(f"metadata missing required keys: {missing}")
    if type(metadata["artifact_version"]) is not int or metadata["artifact_version"] != 1:
        raise ArtifactMismatchError(
            f"unsupported artifact_version: {metadata['artifact_version']!r}; expected 1"
        )

    metadata_features = metadata["feature_names"]
    fitted_features = preprocessor.feature_names_
    if metadata_features != fitted_features:
        raise ArtifactMismatchError(
            "feature order mismatch between metadata and preprocessor: "
            f"metadata={metadata_features}, preprocessor={fitted_features}"
        )
    if metadata["median_fill_values"] != preprocessor.median_fill_values_:
        raise ArtifactMismatchError("median fill values mismatch between metadata and preprocessor")
    if not 0.0 <= float(metadata["operating_threshold"]) <= 1.0:
        raise ArtifactMismatchError("operating_threshold must be between 0 and 1")
    if not metadata["feature_names"]:
        raise ArtifactMismatchError("metadata feature_names cannot be empty")


def save_artifact_bundle(
    binary_model: xgb.XGBClassifier,
    multiclass_model: xgb.XGBClassifier,
    preprocessor: FlowPreprocessor,
    metadata: dict[str, Any],
    artifacts_dir: Path,
) -> None:
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    validate_metadata(metadata, preprocessor)

    binary_model.save_model(artifacts_dir / "model_binary.ubj")
    multiclass_model.save_model(artifacts_dir / "model_multiclass.ubj")
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib", compress=3)
    (artifacts_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_artifact_bundle(artifacts_dir: Path) -> ArtifactBundle:
    artifacts_dir = Path(artifacts_dir)
    paths = {
        "binary model": artifacts_dir / "model_binary.ubj",
        "multiclass model": artifacts_dir / "model_multiclass.ubj",
        "preprocessor": artifacts_dir / "preprocessor.joblib",
        "metadata": artifacts_dir / "model_metadata.json",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise ArtifactMismatchError(
            f"incomplete artifact bundle at {artifacts_dir}; missing: {', '.join(missing)}"
        )

    try:
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        preprocessor = joblib.load(paths["preprocessor"])
    except (OSError, ValueError, TypeError) as exc:
        raise ArtifactMismatchError(
            f"could not read artifact metadata/preprocessor: {exc}"
        ) from exc

    if not isinstance(preprocessor, FlowPreprocessor):
        raise ArtifactMismatchError("preprocessor artifact has an unexpected type")
    validate_metadata(metadata, preprocessor)

    binary_model = xgb.XGBClassifier()
    multiclass_model = xgb.XGBClassifier()
    try:
        binary_model.load_model(paths["binary model"])
        multiclass_model.load_model(paths["multiclass model"])
    except xgb.XGBoostError as exc:
        raise ArtifactMismatchError(f"could not load XGBoost model artifact: {exc}") from exc

    expected_features = len(preprocessor.feature_names_)
    for name, model in (("binary", binary_model), ("multiclass", multiclass_model)):
        if model.n_features_in_ != expected_features:
            raise ArtifactMismatchError(
                f"{name} model expects {model.n_features_in_} features, "
                f"preprocessor provides {expected_features}"
            )

    return ArtifactBundle(binary_model, multiclass_model, preprocessor, metadata)
