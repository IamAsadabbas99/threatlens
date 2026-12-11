"""Dashboard data loading and alert filtering without Streamlit dependencies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

_REQUIRED_METRICS = {
    "dataset",
    "split",
    "models",
    "binary_test",
    "multiclass",
    "temporal_stress_test",
    "curves",
    "confusion_matrices",
    "attack_distribution",
    "latency_ms",
    "generated_at",
}
_REQUIRED_DEMO_COLUMNS = {
    "flow_id",
    "probability",
    "label",
    "risk_score",
    "severity",
    "attack_family",
    "attack_family_confidence",
    "mitre_tactic",
    "mitre_technique_id",
    "data_source",
}


class DashboardDataError(RuntimeError):
    """Raised when committed dashboard data is missing or malformed."""


def load_metrics(path: Path) -> dict[str, Any]:
    """Load and validate the generated metrics document."""

    path = Path(path)
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DashboardDataError(f"Model metrics are missing at {path}.") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise DashboardDataError(f"Model metrics at {path} could not be read.") from exc

    if not isinstance(metrics, dict):
        raise DashboardDataError("Model metrics must contain a JSON object.")
    missing = sorted(_REQUIRED_METRICS - set(metrics))
    if missing:
        raise DashboardDataError(f"Model metrics are missing required fields: {missing}.")
    return metrics


def load_demo_flows(path: Path) -> pd.DataFrame:
    """Load generated synthetic demo flows and verify their display contract."""

    path = Path(path)
    try:
        frame = pd.read_parquet(path)
    except FileNotFoundError as exc:
        raise DashboardDataError(f"Synthetic demo flows are missing at {path}.") from exc
    except (OSError, ValueError) as exc:
        raise DashboardDataError(f"Synthetic demo flows at {path} could not be read.") from exc

    missing = sorted(_REQUIRED_DEMO_COLUMNS - set(frame.columns))
    if missing:
        raise DashboardDataError(f"Demo flows are missing required columns: {missing}.")
    if "source_day" in frame.columns:
        raise DashboardDataError("Demo flows must not expose source-day or source-row metadata.")
    return frame


def filter_alerts(
    frame: pd.DataFrame,
    families: list[str] | tuple[str, ...] | None,
    severities: list[str] | tuple[str, ...] | None,
    min_risk: float,
    destination_port: int | None,
) -> pd.DataFrame:
    """Return a filtered copy; risk boundaries are inclusive."""

    if "risk_score" not in frame.columns:
        raise DashboardDataError("Alert data must include a risk_score column.")

    filtered = frame.copy()
    if families is not None:
        if "attack_family" not in filtered.columns:
            raise DashboardDataError("Alert data must include an attack_family column.")
        filtered = filtered[filtered["attack_family"].isin(list(families))]
    if severities is not None:
        if "severity" not in filtered.columns:
            raise DashboardDataError("Alert data must include a severity column.")
        filtered = filtered[filtered["severity"].isin(list(severities))]

    risk_values = pd.to_numeric(filtered["risk_score"], errors="coerce")
    filtered = filtered[risk_values >= float(min_risk)]

    if destination_port is not None:
        if "Destination Port" not in filtered.columns:
            raise DashboardDataError("Alert data must include Destination Port for port filtering.")
        ports = pd.to_numeric(filtered["Destination Port"], errors="coerce")
        filtered = filtered[ports == int(destination_port)]
    return filtered.copy()
