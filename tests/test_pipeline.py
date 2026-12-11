"""Preprocessing contract tests: leakage-safe column handling and imputation."""

import numpy as np
import pandas as pd
import pytest

from src.features.pipeline import FlowPreprocessor


def _feature_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Flow Duration": [1.0, 2.0, np.nan, 4.0],
            "Packet Length": [10.0, 11.0, 12.0, 13.0],
            "Packet Length Copy": [10.0, 11.0, 12.0, 13.0],
            "constant": [7.0, 7.0, 7.0, 7.0],
            "all_nan": [np.nan, np.nan, np.nan, np.nan],
        }
    )


def test_preprocessor_drops_constant_and_duplicate_columns():
    preprocessor = FlowPreprocessor().fit(_feature_frame())

    assert "constant" not in preprocessor.feature_names_
    assert "all_nan" not in preprocessor.feature_names_
    assert len(preprocessor.dropped_duplicate_columns_) == 1
    assert preprocessor.dropped_duplicate_columns_ == ["Packet Length Copy"]
    assert preprocessor.feature_names_ == ["Flow Duration", "Packet Length"]


def test_preprocessor_imputes_training_medians_and_returns_float32():
    preprocessor = FlowPreprocessor().fit(_feature_frame())
    matrix = preprocessor.transform(_feature_frame())

    assert matrix.dtype == np.float32
    assert matrix.shape == (4, 2)
    # Training median of [1, 2, NaN, 4] is 2.0.
    assert matrix[2, 0] == np.float32(2.0)


def test_transform_rejects_missing_required_feature():
    preprocessor = FlowPreprocessor().fit(_feature_frame())

    with pytest.raises(ValueError, match="missing"):
        preprocessor.transform(_feature_frame().drop(columns=["Flow Duration"]))


def test_transform_ignores_extra_columns_and_preserves_order():
    preprocessor = FlowPreprocessor().fit(_feature_frame())
    frame = _feature_frame()
    frame["later addition"] = 1.0

    matrix = preprocessor.transform(frame[["Packet Length", "later addition", "Flow Duration"]])
    expected_second = frame["Packet Length"].to_numpy(dtype=np.float32)

    assert np.array_equal(matrix[:, 1], expected_second)


def test_fit_transform_matches_fit_then_transform():
    preprocessor = FlowPreprocessor()
    direct = preprocessor.fit_transform(_feature_frame())
    after = FlowPreprocessor().fit(_feature_frame()).transform(_feature_frame())

    assert np.array_equal(direct, after)
