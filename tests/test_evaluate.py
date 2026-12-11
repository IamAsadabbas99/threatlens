"""Evaluation contract tests: metrics, threshold selection, plots, summaries."""

import numpy as np
import pandas as pd
import pytest

from src.model.evaluate import (
    binary_metrics,
    multiclass_metrics,
    save_evaluation_figures,
    select_threshold,
    summarise_models,
)


def test_perfect_classifier_metrics():
    metrics = binary_metrics(
        y_true=np.array([0, 0, 1, 1]),
        probabilities=np.array([0.1, 0.2, 0.9, 0.8]),
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert metrics["support"] == {"benign": 2, "malicious": 2}


def test_known_confusion_matrix_at_threshold():
    metrics = binary_metrics(
        y_true=np.array([0, 0, 1, 1]),
        probabilities=np.array([0.1, 0.6, 0.4, 0.8]),
        threshold=0.5,
    )

    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5


def test_non_finite_or_out_of_range_probabilities_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        binary_metrics(np.array([0, 1]), np.array([0.2, np.nan]))
    with pytest.raises(ValueError, match="between 0 and 1"):
        binary_metrics(np.array([0, 1]), np.array([0.2, 1.2]))


def test_threshold_selection_chooses_highest_threshold_meeting_recall():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    assert select_threshold(y_true, probabilities, target_recall=1.0) == 0.8
    assert select_threshold(y_true, probabilities, target_recall=0.95) == 0.8
    assert select_threshold(y_true, probabilities, target_recall=0.5) == 0.9


def test_threshold_selection_returns_zero_when_impossible():
    assert select_threshold(np.zeros(4), np.array([0.1, 0.2, 0.3, 0.4]), 0.95) == 0.0


def test_multiclass_metrics_report_per_class_support():
    y_true = np.array(["a", "b", "a", "c"])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )

    metrics = multiclass_metrics(y_true, probabilities, class_names=["a", "b", "c"])

    assert metrics["per_class"]["a"]["support"] == 2
    assert metrics["per_class"]["b"]["support"] == 1
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert len(metrics["confusion_matrix"]) == 3


def test_save_evaluation_figures_writes_three_pngs(tmp_path):
    metrics = binary_metrics(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.9, 0.8])
    )

    paths = save_evaluation_figures(metrics, tmp_path)

    assert len(paths) == 3
    assert all(path.exists() and path.suffix == ".png" for path in paths)
    assert {path.name for path in paths} == {
        "confusion_matrix.png",
        "roc_curve.png",
        "precision_recall_curve.png",
    }


def test_summarise_models_returns_sorted_dataframe():
    rows = [
        {"model": "Logistic Regression", "recall": 0.91, "precision": 0.88, "f1": 0.89},
        {"model": "XGBoost", "recall": 0.96, "precision": 0.97, "f1": 0.96},
    ]

    summary = summarise_models(rows)

    assert isinstance(summary, pd.DataFrame)
    assert summary.iloc[0]["model"] == "XGBoost"
    assert list(summary.columns)[:4] == ["model", "recall", "precision", "f1"]
