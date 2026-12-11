"""Training report contract and compact curve serialization tests."""

from __future__ import annotations

import numpy as np

import src.model.train as train
from src.model.evaluate import binary_metrics


def test_binary_metric_curves_are_bounded_for_committed_reports():
    labels = np.tile(np.array([0, 1], dtype=np.int8), 5000)
    scores = np.linspace(0.0, 1.0, len(labels), dtype=np.float64)

    metrics = binary_metrics(labels, scores)

    assert len(metrics["roc_curve"]["fpr"]) <= 2000
    assert len(metrics["pr_curve"]["recall"]) <= 2000
    assert metrics["roc_curve"]["fpr"][0] == 0.0
    assert metrics["roc_curve"]["fpr"][-1] == 1.0


def test_finalized_report_contains_dashboard_contract_views():
    finalize = getattr(train, "finalize_metrics_payload", None)
    assert callable(finalize)

    metrics = {
        "dataset": {"family_counts": {"BENIGN": 9, "DDoS": 3}},
        "binary_test": {
            "roc_curve": {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]},
            "pr_curve": {"precision": [1.0, 0.5], "recall": [1.0, 0.0]},
            "confusion_matrix": {"tn": 8, "fp": 1, "fn": 0, "tp": 3},
        },
        "binary_test_at_0_5": {"confusion_matrix": {"tn": 7, "fp": 2, "fn": 0, "tp": 3}},
        "latency_ms_per_flow": 1.25,
        "temporal_stress_test": {
            "roc_curve": {
                "fpr": [index / 2500 for index in range(2501)],
                "tpr": [index / 2500 for index in range(2501)],
            },
            "pr_curve": {
                "precision": [index / 2500 for index in range(2501)],
                "recall": [index / 2500 for index in range(2501)],
            },
        },
        "models": [
            {
                "model": "Logistic Regression",
                "roc_curve": {"fpr": [0.0, 0.4, 1.0], "tpr": [0.0, 0.6, 1.0]},
                "pr_curve": {"precision": [1.0, 0.7, 0.5], "recall": [1.0, 0.5, 0.0]},
            }
        ],
    }

    finalized = finalize(metrics)

    assert finalized["curves"]["roc"] == metrics["binary_test"]["roc_curve"]
    assert finalized["curves"]["precision_recall"] == metrics["binary_test"]["pr_curve"]
    assert finalized["confusion_matrices"]["test_at_operating_threshold"] == {
        "tn": 8,
        "fp": 1,
        "fn": 0,
        "tp": 3,
    }
    assert finalized["confusion_matrices"]["test_at_0_5"]["fp"] == 2
    assert finalized["attack_distribution"] == {"BENIGN": 9, "DDoS": 3}
    assert finalized["latency_ms"] == 1.25
    assert len(finalized["temporal_stress_test"]["roc_curve"]["fpr"]) <= 2000
    assert "roc_curve" not in finalized["models"][0]
    assert "pr_curve" not in finalized["models"][0]
