"""Split contract tests: determinism, stratification, and temporal isolation."""

import numpy as np
import pandas as pd

from src.model.split import split_train_validation_test, stratified_sample, temporal_split


def _families_frame(rows: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    families = rng.choice(
        ["BENIGN", "DoS", "DDoS", "PortScan", "Bot"], size=rows, p=[0.5, 0.2, 0.15, 0.1, 0.05]
    )
    return pd.DataFrame(
        {
            "flow_id": [f"flow-{index:05d}" for index in range(rows)],
            "Flow Duration": rng.random(rows),
            "Packet Length": rng.random(rows),
            "AttackFamily": families,
            "is_malicious": (families != "BENIGN").astype("int8"),
        }
    )


def _temporal_frame() -> pd.DataFrame:
    frames = []
    for day, rows in [
        ("Monday", 100),
        ("Tuesday", 90),
        ("Wednesday", 90),
        ("Thursday", 80),
        ("Friday", 120),
    ]:
        frame = _families_frame(rows=rows, seed=rows)
        frame["source_day"] = day
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_stratified_sample_is_deterministic_and_sized():
    frame = _families_frame(rows=1000)
    first = stratified_sample(frame, max_rows=200, seed=42)
    second = stratified_sample(frame, max_rows=200, seed=42)

    assert len(first) == 200
    assert first["flow_id"].tolist() == second["flow_id"].tolist()
    # Every family present before sampling survives.
    assert set(first["AttackFamily"]) == set(frame["AttackFamily"])


def test_stratified_sample_keeps_singleton_family():
    frame = _families_frame(rows=100)
    singleton = pd.DataFrame(
        {
            "flow_id": ["rare-flow"],
            "Flow Duration": [1.0],
            "Packet Length": [1.0],
            "AttackFamily": ["Heartbleed"],
            "is_malicious": [1],
        }
    )
    combined = pd.concat([frame, singleton], ignore_index=True)

    sampled = stratified_sample(combined, max_rows=50, seed=42)

    assert len(sampled) == 50
    assert "Heartbleed" in set(sampled["AttackFamily"])


def test_split_is_deterministic_and_preserves_all_rows():
    frame = _families_frame(rows=600)
    split = split_train_validation_test(frame, seed=42)
    split_again = split_train_validation_test(frame, seed=42)

    assert len(split.train) + len(split.validation) + len(split.test) == len(frame)
    assert 0.65 <= len(split.train) / len(frame) <= 0.75
    assert split.train["flow_id"].tolist() == split_again.train["flow_id"].tolist()
    assert split.validation["flow_id"].tolist() == split_again.validation["flow_id"].tolist()
    assert split.test["flow_id"].tolist() == split_again.test["flow_id"].tolist()
    assert not set(split.train["flow_id"]) & set(split.test["flow_id"])
    assert not set(split.validation["flow_id"]) & set(split.test["flow_id"])


def test_split_keeps_singleton_family_in_training():
    frame = _families_frame(rows=200)
    singleton = pd.DataFrame(
        {
            "flow_id": ["rare-flow"],
            "Flow Duration": [1.0],
            "Packet Length": [1.0],
            "AttackFamily": ["Heartbleed"],
            "is_malicious": [1],
        }
    )
    combined = pd.concat([frame, singleton], ignore_index=True)

    split = split_train_validation_test(combined, seed=42)

    assert "rare-flow" in set(split.train["flow_id"])
    assert len(split.train) + len(split.validation) + len(split.test) == len(combined)


def test_temporal_split_never_puts_friday_in_training():
    split = temporal_split(_temporal_frame(), train_rows=120, validation_rows=40, test_rows=60)

    assert set(split.train["source_day"]) <= {"Monday", "Tuesday", "Wednesday", "Thursday"}
    assert set(split.validation["source_day"]) <= {"Monday", "Tuesday", "Wednesday", "Thursday"}
    assert set(split.test["source_day"]) == {"Friday"}
    assert len(split.train) == 120
    assert len(split.validation) == 40
    assert len(split.test) == 60
