"""Cleaning tests for labels, duplicates, infinities, and feature columns."""

import numpy as np
import pandas as pd
import pytest

from src.data.cleaner import clean_dataset


def _raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Destination Port": [80, 80, 8080, 22, 443],
            "Flow Duration": [1.0, 1.0, 5.0, np.inf, -np.inf],
            "Label": [
                "BENIGN",
                "BENIGN",
                "Web Attack \ufffd XSS",
                "Infiltration",
                "Heartbleed",
            ],
            "source_day": ["Monday", "Monday", "Thursday", "Thursday", "Wednesday"],
        }
    )


def test_clean_dataset_removes_duplicates_and_counts_them():
    result = clean_dataset(_raw_frame())

    assert len(result.frame) == 4
    assert result.stats["duplicates_removed"] == 1
    assert result.stats["rows_loaded"] == 5
    assert result.stats["rows_after_duplicates"] == 4


def test_clean_dataset_replaces_infinities_and_counts_them():
    result = clean_dataset(_raw_frame())

    assert result.stats["inf_values_replaced"] == 2
    assert not np.isinf(result.frame["Flow Duration"]).any()
    assert result.frame["Flow Duration"].isna().sum() == 2


def test_clean_dataset_maps_attack_families_and_binary_target():
    result = clean_dataset(_raw_frame())

    families = result.frame["AttackFamily"].tolist()
    assert families == ["BENIGN", "Web Attack", "Other", "Other"]
    assert result.frame["is_malicious"].tolist() == [0, 1, 1, 1]
    assert result.frame["Label"].tolist() == [
        "BENIGN",
        "Web Attack - XSS",
        "Infiltration",
        "Heartbleed",
    ]


def test_feature_columns_exclude_targets_and_metadata():
    result = clean_dataset(_raw_frame())

    assert result.feature_columns == ["Destination Port", "Flow Duration"]
    assert not set(result.feature_columns) & {"Label", "AttackFamily", "is_malicious", "source_day"}


def test_clean_dataset_rejects_unknown_labels():
    frame = _raw_frame()
    frame.loc[0, "Label"] = "NotAnAttack"

    with pytest.raises(ValueError, match="Unknown CICIDS label"):
        clean_dataset(frame)


def test_stats_are_json_friendly():
    import json

    result = clean_dataset(_raw_frame())

    json.dumps(result.stats, default=str)
    assert result.stats["family_counts"]["BENIGN"] == 1
