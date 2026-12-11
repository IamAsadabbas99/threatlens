"""Load the eight raw CICIDS2017 CSV files into one typed frame."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DAY_ORDER = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
LABEL_COLUMN = "Label"
SOURCE_DAY_COLUMN = "source_day"


def source_day_from_filename(filename: str) -> str:
    """Extract the capture day from a CICIDS2017 filename."""

    day = filename.split("-", 1)[0].strip()
    if day not in DAY_ORDER:
        raise ValueError(f"Unexpected CICIDS2017 filename {filename!r}: no known weekday prefix")
    return day


def _day_sort_key(path: Path) -> tuple[int, str]:
    return DAY_ORDER.index(source_day_from_filename(path.name)), path.name.lower()


def _read_one_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    frame.columns = [str(column).strip() for column in frame.columns]

    label_column = next(
        (column for column in frame.columns if column.lower() == LABEL_COLUMN.lower()), None
    )
    if label_column is None:
        raise ValueError(f"{path.name} has no Label column")

    for column in frame.columns:
        if column == label_column:
            continue
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float32")

    frame[label_column] = frame[label_column].astype(str)
    if label_column != LABEL_COLUMN:
        frame = frame.rename(columns={label_column: LABEL_COLUMN})

    frame[SOURCE_DAY_COLUMN] = source_day_from_filename(path.name)
    return frame


def load_raw_dataset(data_dir: Path) -> pd.DataFrame:
    """Read every CSV in ``data_dir`` in weekday order.

    Numeric columns are downcast to float32 to keep the full 2.8M-row dataset
    within memory. ``source_day`` is added for the temporal stress test.
    """

    data_dir = Path(data_dir)
    csv_files = sorted(data_dir.glob("*.csv"), key=_day_sort_key)
    if not csv_files:
        raise FileNotFoundError(
            f"No CICIDS2017 CSV files found in {data_dir}. "
            "Run `python scripts/download_data.py` or point --data-dir at "
            "data/raw/MachineLearningCVE."
        )

    frames = [_read_one_csv(path) for path in csv_files]
    frame = pd.concat(frames, ignore_index=True)
    frame[SOURCE_DAY_COLUMN] = pd.Categorical(
        frame[SOURCE_DAY_COLUMN], categories=list(DAY_ORDER), ordered=True
    )
    return frame
