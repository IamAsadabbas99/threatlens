"""Model evaluation, operating-threshold selection, and report figures."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

BINARY_LABELS = (0, 1)


def _as_binary_arrays(
    y_true: Sequence[Any], probabilities: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true).astype(np.int8)
    scores = np.asarray(probabilities, dtype=np.float64)
    if truth.ndim != 1 or scores.ndim != 1:
        raise ValueError("y_true and probabilities must be one-dimensional")
    if truth.shape[0] != scores.shape[0]:
        raise ValueError("y_true and probabilities must have the same length")
    if not set(np.unique(truth)).issubset(set(BINARY_LABELS)):
        raise ValueError("y_true must contain only binary labels 0 and 1")
    if not np.isfinite(scores).all():
        raise ValueError("probabilities must be finite")
    if not ((scores >= 0.0) & (scores <= 1.0)).all():
        raise ValueError("probabilities must be between 0 and 1")
    return truth, scores


MAX_CURVE_POINTS = 2000


def compact_curve_payload(
    curve: dict[str, list[float]], max_points: int = MAX_CURVE_POINTS
) -> dict[str, list[float]]:
    """Downsample aligned curve series while preserving their first and last points."""

    if max_points < 2:
        raise ValueError("max_points must be at least 2")
    if not curve:
        return curve

    lengths = {len(values) for values in curve.values()}
    if len(lengths) != 1:
        raise ValueError("curve series must have matching lengths")
    size = lengths.pop()
    if size <= max_points:
        return curve

    indices = np.linspace(0, size - 1, num=max_points, dtype=np.int64)
    return {name: [float(values[index]) for index in indices] for name, values in curve.items()}


def _curve_payload(
    truth: np.ndarray, scores: np.ndarray
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    if len(np.unique(truth)) < 2:
        empty: dict[str, list[float]] = {"x": [], "y": []}
        return empty, dict(empty)

    fpr, tpr, _ = roc_curve(truth, scores)
    precision, recall, _ = precision_recall_curve(truth, scores)
    roc_payload = compact_curve_payload(
        {"fpr": [float(value) for value in fpr], "tpr": [float(value) for value in tpr]}
    )
    pr_payload = compact_curve_payload(
        {
            "precision": [float(value) for value in precision],
            "recall": [float(value) for value in recall],
        }
    )
    return roc_payload, pr_payload


def binary_metrics(
    y_true: Sequence[Any],
    probabilities: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Return JSON-safe binary detection metrics at one operating threshold."""

    truth, scores = _as_binary_arrays(y_true, probabilities)
    cutoff = float(threshold)
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    predictions = (scores >= cutoff).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=list(BINARY_LABELS)).ravel()
    roc_auc = float(roc_auc_score(truth, scores)) if len(np.unique(truth)) == 2 else None
    pr_auc = float(average_precision_score(truth, scores)) if truth.sum() > 0 else None
    roc_payload, pr_payload = _curve_payload(truth, scores)

    return {
        "threshold": cutoff,
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "macro_f1": float(f1_score(truth, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, predictions, average="weighted", zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "support": {
            "benign": int((truth == 0).sum()),
            "malicious": int((truth == 1).sum()),
        },
        "predicted_positive": int(predictions.sum()),
        "false_positives": int(fp),
        "roc_curve": roc_payload,
        "pr_curve": pr_payload,
    }


def select_threshold(
    y_true: Sequence[Any],
    probabilities: Sequence[float],
    target_recall: float = 0.95,
) -> float:
    """Return the highest threshold whose recall meets ``target_recall``.

    Returns ``0.0`` when the target is impossible (for example, no malicious
    rows), so callers can detect and document the failure rather than silently
    deploying an unreachable operating point.
    """

    truth, scores = _as_binary_arrays(y_true, probabilities)
    target = float(target_recall)
    if not 0.0 <= target <= 1.0:
        raise ValueError("target_recall must be between 0 and 1")
    positive_scores = scores[truth == 1]
    if positive_scores.size == 0:
        return 0.0
    if target == 0.0:
        return 1.0

    best = 0.0
    found = False
    for candidate in np.unique(scores)[::-1]:
        recall = float((positive_scores >= candidate).mean())
        if recall >= target:
            best = float(candidate)
            found = True
            break
    return best if found else 0.0


def multiclass_metrics(
    y_true: Sequence[Any],
    probabilities: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Return per-class and aggregate metrics for attack-family triage."""

    truth = np.asarray(y_true).astype(str)
    scores = np.asarray(probabilities, dtype=np.float64)
    names = [str(name) for name in class_names]
    if scores.ndim != 2 or scores.shape != (len(truth), len(names)):
        raise ValueError("probabilities must have shape (n_samples, n_classes)")
    if not np.isfinite(scores).all():
        raise ValueError("probabilities must be finite")

    indices = {name: index for index, name in enumerate(names)}
    unknown = sorted(set(truth) - set(indices))
    if unknown:
        raise ValueError(f"y_true contains classes not present in class_names: {unknown}")
    encoded = np.array([indices[label] for label in truth])
    predictions = scores.argmax(axis=1)

    precision, recall, f1, support = precision_recall_fscore_support(
        encoded,
        predictions,
        labels=list(range(len(names))),
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(names)
    }
    matrix = confusion_matrix(encoded, predictions, labels=list(range(len(names))))

    return {
        "accuracy": float(accuracy_score(encoded, predictions)),
        "macro_f1": float(f1_score(encoded, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(encoded, predictions, average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
        "class_names": names,
    }


def save_evaluation_figures(metrics: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Write confusion-matrix, ROC, and precision-recall PNGs."""

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    matrix = metrics["confusion_matrix"]
    cells = np.array([[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]])

    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(cells, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{cells[row, column]:,}",
                ha="center",
                va="center",
                color="white" if cells[row, column] > cells.max() / 2 else "#111827",
                fontsize=12,
            )
    axis.set_xticks([0, 1], labels=["pred benign", "pred malicious"])
    axis.set_yticks([0, 1], labels=["benign", "malicious"])
    axis.set_title(f"Confusion matrix @ {metrics.get('threshold', 0.5):.3f}")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    confusion_path = figures_dir / "confusion_matrix.png"
    figure.savefig(confusion_path, dpi=150)
    plt.close(figure)

    roc = metrics.get("roc_curve", {})
    figure, axis = plt.subplots(figsize=(5, 4))
    if roc.get("fpr"):
        axis.plot(roc["fpr"], roc["tpr"], color="#2563eb", linewidth=2, label="ROC")
        axis.plot([0, 1], [0, 1], color="#9ca3af", linestyle="--", linewidth=1)
        axis.legend(loc="lower right")
    else:
        axis.text(0.5, 0.5, "ROC needs both classes", ha="center", va="center")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ROC curve")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    roc_path = figures_dir / "roc_curve.png"
    figure.savefig(roc_path, dpi=150)
    plt.close(figure)

    precision_recall = metrics.get("pr_curve", {})
    figure, axis = plt.subplots(figsize=(5, 4))
    if precision_recall.get("recall"):
        axis.plot(
            precision_recall["recall"],
            precision_recall["precision"],
            color="#059669",
            linewidth=2,
            label="Precision-recall",
        )
        axis.legend(loc="lower left")
    else:
        axis.text(0.5, 0.5, "PR curve needs malicious rows", ha="center", va="center")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall curve")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    pr_path = figures_dir / "precision_recall_curve.png"
    figure.savefig(pr_path, dpi=150)
    plt.close(figure)

    return [confusion_path, roc_path, pr_path]


def summarise_models(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Build a comparison table sorted by F1, with numeric columns rounded."""

    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return frame
    preferred = ["model", "recall", "precision", "f1", "macro_f1", "roc_auc", "pr_auc", "accuracy"]
    ordered = [column for column in preferred if column in frame.columns]
    ordered += [column for column in frame.columns if column not in ordered]
    frame = frame[ordered]
    if "f1" in frame.columns:
        frame = frame.sort_values("f1", ascending=False).reset_index(drop=True)
    numeric = frame.select_dtypes(include="number").columns
    frame[numeric] = frame[numeric].round(4)
    return frame
