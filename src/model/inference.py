"""Validated binary inference and cached SHAP explanations."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from src.model.artifacts import ArtifactBundle, ArtifactMismatchError, load_artifact_bundle
from src.taxonomy import mitre_for, risk_score, severity_for


class FeatureValidationError(ValueError):
    """A request's feature names or values do not match the model contract."""

    def __init__(
        self,
        message: str,
        *,
        missing: list[str] | None = None,
        unexpected: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.missing = missing or []
        self.unexpected = unexpected or []


class ThreatDetector:
    """Run binary detection, triage-family prediction, and log-odds SHAP."""

    def __init__(self, bundle: ArtifactBundle) -> None:
        self.binary_model = bundle.binary_model
        self.multiclass_model = bundle.multiclass_model
        self.preprocessor = bundle.preprocessor
        self.metadata = bundle.metadata
        self.feature_names = list(bundle.preprocessor.feature_names_)
        self.operating_threshold = float(bundle.metadata["operating_threshold"])
        self.attack_families = list(bundle.metadata["attack_families"])
        self.model_version = str(bundle.metadata["model_version"])
        self._explainer: shap.TreeExplainer | None = None

    @classmethod
    def load(cls, artifacts_dir: Path) -> ThreatDetector:
        try:
            bundle = load_artifact_bundle(artifacts_dir)
        except ArtifactMismatchError:
            raise
        return cls(bundle)

    def _validated_features(
        self, features: Mapping[str, Any]
    ) -> tuple[dict[str, float], np.ndarray]:
        if not isinstance(features, Mapping):
            raise FeatureValidationError(
                "features must be an object mapping feature names to numbers"
            )
        provided = set(features)
        required = set(self.feature_names)
        missing = sorted(required - provided)
        unexpected = sorted(provided - required)
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing required features: {missing}")
            if unexpected:
                details.append(f"unexpected features: {unexpected}")
            raise FeatureValidationError("; ".join(details), missing=missing, unexpected=unexpected)

        clean: dict[str, float] = {}
        for name in self.feature_names:
            try:
                value = float(features[name])
            except (TypeError, ValueError, OverflowError) as exc:
                raise FeatureValidationError(f"feature {name!r} must be numeric") from exc
            if not np.isfinite(value):
                raise FeatureValidationError(f"feature {name!r} must be finite")
            clean[name] = value
        frame = pd.DataFrame([clean], columns=self.feature_names)
        return clean, self.preprocessor.transform(frame)

    def _predict_validated(self, clean: dict[str, float], matrix: np.ndarray) -> dict[str, Any]:
        probability = float(self.binary_model.predict_proba(matrix)[0, 1])
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise RuntimeError("binary model returned an invalid probability")

        malicious = probability >= self.operating_threshold
        label = "malicious" if malicious else "benign"
        severity = severity_for(probability, self.operating_threshold) if malicious else "none"
        if malicious:
            family_probabilities = np.asarray(
                self.multiclass_model.predict_proba(matrix)[0], dtype=float
            )
            if not np.isfinite(family_probabilities).all():
                raise RuntimeError("multiclass model returned invalid probabilities")
            class_index = int(family_probabilities.argmax())
            family = (
                self.attack_families[class_index]
                if class_index < len(self.attack_families)
                else "Unclassified"
            )
            confidence = float(family_probabilities[class_index])
            if family == "BENIGN" or family == "Other":
                family = "Unclassified" if family == "BENIGN" else family
            if family == "Unclassified":
                confidence = None
        else:
            family = "BENIGN"
            confidence = None

        return {
            "label": label,
            "probability": probability,
            "operating_threshold": self.operating_threshold,
            "risk_score": risk_score(probability),
            "severity": severity,
            "attack_family": family,
            "attack_family_confidence": confidence,
            "mitre": mitre_for(family),
        }

    def predict(self, features: Mapping[str, Any]) -> dict[str, Any]:
        clean, matrix = self._validated_features(features)
        return self._predict_validated(clean, matrix)

    def _get_explainer(self) -> shap.TreeExplainer:
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.binary_model, model_output="raw")
        return self._explainer

    def explain(self, features: Mapping[str, Any]) -> dict[str, Any]:
        clean, matrix = self._validated_features(features)
        prediction = self._predict_validated(clean, matrix)
        explainer = self._get_explainer()
        values = np.asarray(explainer.shap_values(matrix), dtype=np.float64)
        if values.ndim == 3:
            values = values[0, :, -1]
        else:
            values = values.reshape(-1, len(self.feature_names))[0]

        base = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
        base_value = float(base[-1] if base.size > 1 else base[0])
        if not np.isfinite(values).all() or not np.isfinite(base_value):
            raise RuntimeError("SHAP returned non-finite log-odds contributions")

        order = np.argsort(np.abs(values))[::-1][:10]
        contributions = [
            {
                "feature": self.feature_names[index],
                "value": clean[self.feature_names[index]],
                "shap_value": float(values[index]),
                "direction": "increases" if values[index] >= 0 else "decreases",
            }
            for index in order
        ]
        return {
            **prediction,
            "output_space": "log_odds",
            "base_value": base_value,
            "contributions": contributions,
        }

    def model_info(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "feature_count": len(self.feature_names),
            "operating_threshold": self.operating_threshold,
            "attack_families": self.attack_families,
            "training_dataset": self.metadata.get("training_dataset"),
        }
