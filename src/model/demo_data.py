"""Generate clearly synthetic dashboard flows from aggregate feature quantiles."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from src.taxonomy import mitre_for, risk_score, severity_for


class ScoringDetector(Protocol):
    def score_frame(self, frame: pd.DataFrame) -> pd.DataFrame: ...


def aggregate_feature_quantiles(
    frame: pd.DataFrame,
    feature_columns: list[str],
    family_column: str = "AttackFamily",
) -> dict[str, dict[str, list[float]]]:
    """Compute p10/p25/p50/p75/p90 values only (never retain source rows)."""

    quantiles: dict[str, dict[str, list[float]]] = {}
    for family, group in frame.groupby(family_column, observed=True, sort=True):
        per_feature: dict[str, list[float]] = {}
        for column in feature_columns:
            values = pd.to_numeric(group[column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            clean = values.dropna()
            if clean.empty:
                continue
            per_feature[column] = [
                float(value) for value in clean.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
            ]
        if per_feature:
            quantiles[str(family)] = per_feature
    return quantiles


def _sample_from_quantiles(
    quantiles: dict[str, dict[str, list[float]]],
    families: list[str],
    feature_columns: list[str],
    n: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    family_names = [family for family in families if family in quantiles]
    if not family_names:
        raise ValueError("no aggregate quantiles available to generate demo flows")

    probabilities = np.full(len(family_names), 1.0 / len(family_names))
    selected = rng.choice(family_names, size=n, p=probabilities)
    rows: list[dict[str, float]] = []
    for family in selected:
        row: dict[str, float] = {}
        family_quantiles = quantiles[family]
        for feature in feature_columns:
            points = family_quantiles.get(feature)
            if not points:
                row[feature] = 0.0
                continue
            # Piecewise-linear interpolation between the aggregate quantile points.
            q = np.asarray(points, dtype=np.float64)
            q_positions = np.linspace(0.1, 0.9, num=len(q))
            value = float(np.interp(rng.uniform(0.1, 0.9), q_positions, q))
            row[feature] = max(0.0, value) if np.isfinite(value) else 0.0
        rows.append(row)
    return pd.DataFrame(rows, columns=feature_columns)


def generate_demo_flows(
    n: int,
    detector: ScoringDetector,
    output_path: Path,
    *,
    quantiles: dict[str, dict[str, list[float]]],
    feature_columns: list[str],
    threshold: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic feature vectors from aggregate quantiles and score.

    No source row is copied into the output. The schema contains only numeric
    model features and explicitly labelled demo metadata; ``source_day`` and
    raw dataset labels are never included.
    """

    if n < 1:
        raise ValueError("n must be at least one")
    base = _sample_from_quantiles(
        quantiles,
        list(quantiles),
        feature_columns,
        n,
        seed,
    )
    predictions = detector.score_frame(base)
    if len(predictions) != len(base):
        raise ValueError("detector returned a different number of rows than it received")

    frame = base.copy()
    probabilities = predictions["probability"].astype(float).to_numpy()
    families = predictions["attack_family"].astype(str).to_numpy()
    confidences = predictions["attack_family_confidence"].astype(float).to_numpy()

    frame.insert(0, "flow_id", [f"DEMO-{index:04d}" for index in range(1, n + 1)])
    frame["probability"] = probabilities
    frame["label"] = np.where(probabilities >= threshold, "MALICIOUS", "BENIGN")
    frame["risk_score"] = [risk_score(value) for value in probabilities]
    frame["severity"] = [severity_for(value, threshold) for value in probabilities]
    frame["attack_family"] = [
        family if label == "MALICIOUS" else "BENIGN"
        for family, label in zip(families, frame["label"], strict=True)
    ]
    frame["attack_family_confidence"] = confidences

    mappings = [mitre_for(family) for family in frame["attack_family"]]
    frame["mitre_tactic"] = [mapping["tactic"] if mapping else None for mapping in mappings]
    frame["mitre_technique_id"] = [
        mapping["technique_id"] if mapping else None for mapping in mappings
    ]
    frame["mitre_technique_name"] = [
        mapping["technique_name"] if mapping else None for mapping in mappings
    ]
    frame["data_source"] = "synthetic_aggregate_quantiles"
    frame.attrs["disclaimer"] = (
        "Synthetic demo flows generated from aggregate per-family quantiles; "
        "not raw CICIDS2017 records."
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
    return frame
