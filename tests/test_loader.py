"""Loader tests for the CICIDS2017 CSV directory."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import load_raw_dataset, source_day_from_filename


def _write_csv(path: Path, labels: list[str], durations: list[float]) -> None:
    frame = pd.DataFrame(
        {
            "Destination Port": [80, 443, 22][: len(labels)],
            "Flow Duration": durations,
            "Label": labels,
        }
    )
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def test_source_day_from_real_filename():
    assert source_day_from_filename("Monday-WorkingHours.pcap_ISCX.csv") == "Monday"
    assert source_day_from_filename("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv") == "Friday"


def test_load_raw_dataset_strips_columns_and_adds_source_day(tmp_path):
    _write_csv(tmp_path / "Monday-WorkingHours.pcap_ISCX.csv", ["BENIGN"], [1.0])
    _write_csv(tmp_path / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", ["DDoS"], [2.0])

    frame = load_raw_dataset(tmp_path)

    assert list(frame.columns) == ["Destination Port", "Flow Duration", "Label", "source_day"]
    assert frame["source_day"].tolist() == ["Monday", "Friday"]
    assert frame["Flow Duration"].dtype == "float32"


def test_load_raw_dataset_with_no_csv_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="MachineLearningCVE"):
        load_raw_dataset(tmp_path)
