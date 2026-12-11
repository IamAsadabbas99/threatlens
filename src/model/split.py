"""Deterministic, leakage-aware sampling and splitting.

Primary protocol: stratified by attack family. Temporal stress test: fit on
Monday-Thursday and evaluate on Friday, with independent preprocessing and
threshold selection performed by the training pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TEMPORAL_TRAIN_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday")
FRIDAY = "Friday"


@dataclass(frozen=True)
class DatasetSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


TemporalSplit = DatasetSplit


def _allocate_stratified(counts: pd.Series, max_rows: int) -> dict[object, int]:
    """Allocate sample counts with quotas, one-per-class minimum, and rounding."""

    total_rows = int(counts.sum())
    if max_rows >= total_rows:
        return {key: int(value) for key, value in counts.items()}
    if max_rows < len(counts):
        raise ValueError(
            f"cannot sample {max_rows} rows while keeping all {len(counts)} classes; "
            "increase max_rows"
        )

    fraction = max_rows / total_rows
    allocation: dict[object, int] = {}
    remainders: list[tuple[float, object]] = []
    for key, count in counts.items():
        exact = int(count) * fraction
        take = max(1, int(np.floor(exact)))
        take = min(take, int(count))
        allocation[key] = take
        remainders.append((exact - take, key))

    current = sum(allocation.values())
    while current > max_rows:
        candidates = [key for key in allocation if allocation[key] > 1]
        if not candidates:
            break
        key = max(candidates, key=lambda item: allocation[item])
        allocation[key] -= 1
        current -= 1

    for _, key in sorted(remainders, key=lambda item: (-item[0], str(item[1]))):
        if current >= max_rows:
            break
        if allocation[key] < int(counts[key]):
            allocation[key] += 1
            current += 1

    # Deterministic top-up if rounding left us short.
    if current < max_rows:
        for key, count in counts.items():
            add = min(int(count) - allocation[key], max_rows - current)
            allocation[key] += add
            current += add
            if current >= max_rows:
                break
    return allocation


def stratified_sample(
    frame: pd.DataFrame,
    max_rows: int,
    seed: int = 42,
    stratify_column: str = "AttackFamily",
) -> pd.DataFrame:
    """Sample at most ``max_rows`` rows while keeping every class represented."""

    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    if len(frame) <= max_rows:
        return frame.reset_index(drop=True)
    if stratify_column not in frame.columns:
        raise ValueError(f"frame is missing stratify column {stratify_column!r}")

    work = frame.reset_index(drop=True)
    counts = work[stratify_column].astype(str).value_counts()
    allocation = _allocate_stratified(counts, max_rows)
    rng = np.random.default_rng(seed)

    parts: list[pd.DataFrame] = []
    for key, _count in counts.items():
        group = work[work[stratify_column].astype(str) == key]
        take = group.sample(
            n=min(allocation[key], len(group)), random_state=int(rng.integers(2**31))
        )
        parts.append(take)

    sampled = pd.concat(parts).sort_index()
    return sampled.reset_index(drop=True)


def split_train_validation_test(
    frame: pd.DataFrame,
    seed: int = 42,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    stratify_column: str = "AttackFamily",
) -> DatasetSplit:
    """Split deterministically into 70/15/15, keeping rare classes in training."""

    if stratify_column not in frame.columns:
        raise ValueError(f"frame is missing stratify column {stratify_column!r}")
    if not 0.0 < train_fraction < 1.0 or not 0.0 <= validation_fraction < 1.0:
        raise ValueError("invalid split fractions")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train and validation fractions must leave a test set")

    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    rng = np.random.default_rng(seed)

    for _key, group in frame.groupby(frame[stratify_column].astype(str), sort=True):
        group = group.sample(frac=1.0, random_state=int(rng.integers(2**31)))
        rows = len(group)
        if rows == 1:
            train_parts.append(group)
            continue
        if rows == 2:
            train_parts.append(group.iloc[[0]])
            validation_parts.append(group.iloc[[1]])
            continue

        test_rows = max(1, int(round(rows * (1.0 - train_fraction - validation_fraction))))
        validation_rows = max(1, int(round(rows * validation_fraction)))
        if test_rows + validation_rows >= rows:
            test_rows = 1
            validation_rows = 1
        train_rows = rows - validation_rows - test_rows

        split_point = train_rows
        validation_end = train_rows + validation_rows
        train_parts.append(group.iloc[:split_point])
        validation_parts.append(group.iloc[split_point:validation_end])
        test_parts.append(group.iloc[validation_end:])

    def _combine(parts: list[pd.DataFrame]) -> pd.DataFrame:
        if not parts:
            return frame.iloc[0:0].copy()
        return pd.concat(parts).sort_index().reset_index(drop=True)

    return DatasetSplit(_combine(train_parts), _combine(validation_parts), _combine(test_parts))


def temporal_split(
    frame: pd.DataFrame,
    train_rows: int = 500_000,
    validation_rows: int = 100_000,
    test_rows: int = 150_000,
    seed: int = 42,
    stratify_column: str = "AttackFamily",
) -> TemporalSplit:
    """Build the Monday-Thursday → Friday generalisation protocol."""

    if "source_day" not in frame.columns:
        raise ValueError("frame is missing 'source_day'; load data with src.data.loader")
    for name, value in (
        ("train_rows", train_rows),
        ("validation_rows", validation_rows),
        ("test_rows", test_rows),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")

    days = frame["source_day"].astype(str)
    mon_thu = frame[days.isin(TEMPORAL_TRAIN_DAYS)]
    friday = frame[days == FRIDAY]
    if mon_thu.empty or friday.empty:
        raise ValueError("temporal split needs both Monday-Thursday rows and Friday rows")

    mon_thu_sample = stratified_sample(
        mon_thu, train_rows + validation_rows, seed=seed, stratify_column=stratify_column
    )
    train = stratified_sample(
        mon_thu_sample, train_rows, seed=seed + 1, stratify_column=stratify_column
    )
    validation = mon_thu_sample.drop(index=train.index).reset_index(drop=True)
    train = train.reset_index(drop=True)

    # The Friday stress test is binarised, so stratify on the binary target.
    test_stratify = "is_malicious" if "is_malicious" in friday.columns else stratify_column
    test = stratified_sample(friday, test_rows, seed=seed + 2, stratify_column=test_stratify)

    return TemporalSplit(train=train, validation=validation, test=test)
