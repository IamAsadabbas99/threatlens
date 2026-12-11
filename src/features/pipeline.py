"""Leakage-safe numeric preprocessing for network-flow features.

The preprocessor is deliberately small and serialisable: it records the
training medians and the exact feature order so inference can validate that a
request matches the artifact. All fitting happens on training rows only.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd


def _column_hash(series: pd.Series) -> str:
    hashed = pd.util.hash_pandas_object(series, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


class FlowPreprocessor:
    """Drop unusable columns, impute training medians, and return float32."""

    def __init__(self) -> None:
        self.feature_names_: list[str] = []
        self.median_fill_values_: dict[str, float] = {}
        self.dropped_constant_columns_: list[str] = []
        self.dropped_duplicate_columns_: list[str] = []
        self._fitted = False

    def fit(self, frame: pd.DataFrame) -> FlowPreprocessor:
        if frame.empty or frame.shape[1] == 0:
            raise ValueError("cannot fit FlowPreprocessor on an empty frame")

        dropped_constant = [
            column for column in frame.columns if frame[column].nunique(dropna=True) <= 1
        ]
        remaining = [column for column in frame.columns if column not in dropped_constant]

        dropped_duplicates: list[str] = []
        kept: list[str] = []
        seen: dict[str, list[str]] = {}
        for column in remaining:
            digest = _column_hash(frame[column])
            duplicate_of = next(
                (
                    candidate
                    for candidate in seen.get(digest, [])
                    if frame[column].equals(frame[candidate])
                ),
                None,
            )
            if duplicate_of is not None:
                dropped_duplicates.append(column)
                continue
            kept.append(column)
            seen.setdefault(digest, []).append(column)

        medians = {column: float(frame[column].median()) for column in kept}
        if any(np.isnan(value) for value in medians.values()):
            raise ValueError("a retained feature is entirely NaN; it should have been dropped")

        self.feature_names_ = kept
        self.median_fill_values_ = medians
        self.dropped_constant_columns_ = dropped_constant
        self.dropped_duplicate_columns_ = dropped_duplicates
        self._fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FlowPreprocessor must be fitted before transform")
        missing = [column for column in self.feature_names_ if column not in frame.columns]
        if missing:
            raise ValueError(f"frame is missing required features: {missing}")

        values = frame[self.feature_names_].to_numpy(dtype=np.float64, copy=True)
        values[~np.isfinite(values)] = np.nan
        medians = np.array([self.median_fill_values_[name] for name in self.feature_names_])
        values = np.where(np.isnan(values), medians, values)
        return values.astype(np.float32)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)

    def to_metadata(self) -> dict[str, Any]:
        """Return the JSON-safe portion of the fitted state."""

        return {
            "feature_names": list(self.feature_names_),
            "median_fill_values": dict(self.median_fill_values_),
            "dropped_constant_columns": list(self.dropped_constant_columns_),
            "dropped_duplicate_columns": list(self.dropped_duplicate_columns_),
        }
