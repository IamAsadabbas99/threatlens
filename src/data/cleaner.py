"""Clean raw CICIDS2017 flows and derive product targets.

The cleaner does not resample or split: those are modelling decisions made
later under the temporal/stratified protocols. Here we only make the data
honest and typed, and record every adjustment for the data-quality report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.taxonomy import attack_family, normalise_label

TARGET_COLUMNS = ("Label", "AttackFamily", "is_malicious", "source_day")
LABEL_COLUMN = "Label"
SOURCE_DAY_COLUMN = "source_day"


@dataclass(frozen=True)
class CleanedDataset:
    """A cleaned frame plus the feature list and JSON-friendly audit stats."""

    frame: pd.DataFrame
    feature_columns: list[str]
    stats: dict[str, Any]


def _json_counts(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


def clean_dataset(raw: pd.DataFrame) -> CleanedDataset:
    """Return a deduplicated frame with canonical labels and binary targets.

    - Exact duplicate flows are removed (ignoring capture day so a flow that
      appears on two days is not counted twice).
    - ``+inf``/``-inf`` are replaced with ``NaN`` and counted.
    - ``Label`` is normalised; unknown labels raise ``ValueError``.
    - ``AttackFamily`` and ``is_malicious`` are derived.
    """

    if LABEL_COLUMN not in raw.columns:
        raise ValueError(f"raw frame is missing the {LABEL_COLUMN!r} column")
    if SOURCE_DAY_COLUMN not in raw.columns:
        raise ValueError(f"raw frame is missing the {SOURCE_DAY_COLUMN!r} column")

    rows_loaded = len(raw)
    work = raw.copy()

    work[LABEL_COLUMN] = [normalise_label(value) for value in work[LABEL_COLUMN]]

    dedupe_columns = [column for column in work.columns if column != SOURCE_DAY_COLUMN]
    duplicates_before = int(work.duplicated(subset=dedupe_columns).sum())
    work = work.drop_duplicates(subset=dedupe_columns, keep="first").reset_index(drop=True)
    rows_after_duplicates = len(work)

    feature_columns = [column for column in work.columns if column not in TARGET_COLUMNS]
    numeric = work[feature_columns].to_numpy(dtype=np.float64, copy=True)
    inf_mask = np.isinf(numeric)
    inf_values_replaced = int(inf_mask.sum())
    if inf_values_replaced:
        numeric[inf_mask] = np.nan
        work[feature_columns] = numeric.astype("float32")

    work["AttackFamily"] = [attack_family(label) for label in work[LABEL_COLUMN]]
    work["is_malicious"] = (work["AttackFamily"] != "BENIGN").astype("int8")

    stats: dict[str, Any] = {
        "rows_loaded": int(rows_loaded),
        "rows_after_duplicates": int(rows_after_duplicates),
        "duplicates_removed": int(duplicates_before),
        "inf_values_replaced": inf_values_replaced,
        "feature_count": len(feature_columns),
        "label_counts": _json_counts(work[LABEL_COLUMN]),
        "family_counts": _json_counts(work["AttackFamily"]),
        "malicious_rows": int(work["is_malicious"].sum()),
        "benign_rows": int((work["is_malicious"] == 0).sum()),
        "source_day_counts": _json_counts(work[SOURCE_DAY_COLUMN]),
        "missing_values_by_feature": {
            column: int(count)
            for column, count in work[feature_columns].isna().sum().items()
            if int(count) > 0
        },
    }
    return CleanedDataset(frame=work, feature_columns=feature_columns, stats=stats)
