"""Reproducible CICIDS2017 model training and report generation.

Examples:
    python -m src.model.train
    python -m src.model.train --max-rows 20000 --no-temporal --quick
    python -m src.model.train --data-dir data/raw/MachineLearningCVE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    ARTIFACTS_DIR,
    MAX_MODEL_ROWS,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_RECALL,
)
from src.data.cleaner import clean_dataset
from src.data.loader import load_raw_dataset
from src.features.pipeline import FlowPreprocessor
from src.model.artifacts import save_artifact_bundle
from src.model.demo_data import aggregate_feature_quantiles, generate_demo_flows
from src.model.evaluate import (
    binary_metrics,
    compact_curve_payload,
    multiclass_metrics,
    save_evaluation_figures,
    select_threshold,
    summarise_models,
)
from src.model.split import split_train_validation_test, stratified_sample, temporal_split


class _TrainingScorer:
    """Score demo rows using the just-fitted binary and multiclass models."""

    def __init__(self, binary_model, multiclass_model, preprocessor, multiclass_names, threshold):
        self.binary_model = binary_model
        self.multiclass_model = multiclass_model
        self.preprocessor = preprocessor
        self.multiclass_names = multiclass_names
        self.threshold = threshold

    def score_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        matrix = self.preprocessor.transform(frame)
        probabilities = self.binary_model.predict_proba(matrix)[:, 1]
        multi = self.multiclass_model.predict_proba(matrix)
        class_indices = multi.argmax(axis=1)
        names = np.asarray(self.multiclass_names, dtype=object)[class_indices]
        # Do not let the context classifier contradict authoritative binary output.
        families = [
            (
                str(name)
                if probability >= self.threshold and str(name) != "BENIGN"
                else "Unclassified"
                if probability >= self.threshold
                else "BENIGN"
            )
            for name, probability in zip(names, probabilities, strict=True)
        ]
        return pd.DataFrame(
            {
                "probability": probabilities,
                "attack_family": families,
                "attack_family_confidence": multi.max(axis=1),
            },
            index=frame.index,
        )


def _json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8"
    )


def finalize_metrics_payload(metrics: dict[str, Any]) -> dict[str, Any]:
    """Add stable dashboard views and bound serialized chart data."""

    for name in ("binary_test", "binary_test_at_0_5", "temporal_stress_test"):
        model_metrics = metrics.get(name)
        if not model_metrics:
            continue
        for curve_name in ("roc_curve", "pr_curve"):
            curve = model_metrics.get(curve_name)
            if curve:
                model_metrics[curve_name] = compact_curve_payload(curve)

    for model_metrics in metrics.get("models", []):
        model_metrics.pop("roc_curve", None)
        model_metrics.pop("pr_curve", None)

    binary_test = metrics.get("binary_test", {})
    binary_test_at_0_5 = metrics.get("binary_test_at_0_5", {})
    metrics["curves"] = {
        "roc": binary_test.get("roc_curve", {}),
        "precision_recall": binary_test.get("pr_curve", {}),
    }
    metrics["confusion_matrices"] = {
        "test_at_operating_threshold": binary_test.get("confusion_matrix", {}),
        "test_at_0_5": binary_test_at_0_5.get("confusion_matrix", {}),
    }
    metrics["attack_distribution"] = metrics.get("dataset", {}).get("family_counts", {})
    metrics["latency_ms"] = metrics.get("latency_ms_per_flow")
    return metrics


def _stratified_weights(labels: np.ndarray) -> np.ndarray:
    return compute_sample_weight(class_weight="balanced", y=labels)


def _build_binary_models(seed: int, quick: bool) -> dict[str, Any]:
    n_estimators = 120 if quick else 350
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed
            ),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=60 if quick else 180,
            max_depth=18,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=8,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            min_child_weight=2,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        ),
    }


def _fit_binary_models(x_train, y_train, x_val, y_val, seed: int, quick: bool):
    comparisons: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    for name, model in _build_binary_models(seed, quick).items():
        start = time.perf_counter()
        if name == "XGBoost":
            model.set_params(
                scale_pos_weight=max(
                    1.0, float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
                )
            )
        model.fit(x_train, y_train)
        elapsed = time.perf_counter() - start
        probabilities = model.predict_proba(x_val)[:, 1]
        metrics = binary_metrics(y_val, probabilities, threshold=0.5)
        comparisons.append(
            {
                "model": name,
                **{
                    key: metrics[key]
                    for key in (
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "macro_f1",
                        "roc_auc",
                        "pr_auc",
                    )
                },
                "fit_seconds": elapsed,
            }
        )
        fitted[name] = model
    return fitted, comparisons


def _fit_multiclass(x_train, y_train, x_test, y_test, seed: int, quick: bool):
    class_names = sorted(set(map(str, y_train)))
    mapping = {name: index for index, name in enumerate(class_names)}
    y_encoded = np.array([mapping[str(value)] for value in y_train], dtype=np.int32)
    model = xgb.XGBClassifier(
        n_estimators=120 if quick else 350,
        max_depth=7,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=len(class_names),
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
    weights = _stratified_weights(y_encoded)
    model.fit(x_train, y_encoded, sample_weight=weights)
    encoded_test = np.array([mapping.get(str(value), 0) for value in y_test], dtype=np.int32)
    metrics = multiclass_metrics(y_test, model.predict_proba(x_test), class_names)
    return model, class_names, metrics, encoded_test


def _temporal_stress_test(
    cleaned: pd.DataFrame, feature_columns: list[str], seed: int, quick: bool
):
    rows = 30_000 if quick else None
    if rows is None:
        split = temporal_split(cleaned, seed=seed)
    else:
        split = temporal_split(
            cleaned,
            train_rows=rows,
            validation_rows=max(5_000, rows // 5),
            test_rows=max(8_000, rows // 3),
            seed=seed,
        )
    preprocessor = FlowPreprocessor().fit(split.train[feature_columns])
    x_train = preprocessor.transform(split.train[feature_columns])
    x_val = preprocessor.transform(split.validation[feature_columns])
    x_test = preprocessor.transform(split.test[feature_columns])
    y_train = split.train["is_malicious"].to_numpy(dtype=np.int8)
    y_val = split.validation["is_malicious"].to_numpy(dtype=np.int8)
    y_test = split.test["is_malicious"].to_numpy(dtype=np.int8)
    model = xgb.XGBClassifier(
        n_estimators=80 if quick else 300,
        max_depth=8,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
        scale_pos_weight=max(1.0, float((y_train == 0).sum() / max(1, (y_train == 1).sum()))),
    )
    model.fit(x_train, y_train)
    validation_probabilities = model.predict_proba(x_val)[:, 1]
    threshold = select_threshold(y_val, validation_probabilities, TARGET_RECALL)
    test_probabilities = model.predict_proba(x_test)[:, 1]
    metrics = binary_metrics(y_test, test_probabilities, threshold)
    metrics.update(
        {
            "protocol": "Monday-Thursday train/validation; Friday test",
            "train_rows": len(split.train),
            "validation_rows": len(split.validation),
            "test_rows": len(split.test),
            "threshold_selected_on_validation": threshold,
            "target_recall": TARGET_RECALL,
        }
    )
    return metrics


def train_models(
    data_dir: Path,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    max_rows: int = MAX_MODEL_ROWS,
    seed: int = RANDOM_STATE,
    temporal: bool = True,
    quick: bool = False,
) -> dict[str, Any]:
    """Train baselines and XGBoost, select threshold on validation, export bundle."""

    data_dir = Path(data_dir)
    artifacts_dir = Path(artifacts_dir)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw_dataset(data_dir)
    cleaned_result = clean_dataset(raw)
    cleaned = cleaned_result.frame
    _json_write(reports_dir / "data_quality.json", cleaned_result.stats)

    sample = stratified_sample(cleaned, max_rows=max_rows, seed=seed)
    split = split_train_validation_test(sample, seed=seed)
    feature_columns = cleaned_result.feature_columns
    preprocessor = FlowPreprocessor().fit(split.train[feature_columns])
    x_train = preprocessor.transform(split.train[feature_columns])
    x_val = preprocessor.transform(split.validation[feature_columns])
    x_test = preprocessor.transform(split.test[feature_columns])
    y_train = split.train["is_malicious"].to_numpy(dtype=np.int8)
    y_val = split.validation["is_malicious"].to_numpy(dtype=np.int8)
    y_test = split.test["is_malicious"].to_numpy(dtype=np.int8)

    models, comparison_rows = _fit_binary_models(x_train, y_train, x_val, y_val, seed, quick)
    binary_model = models["XGBoost"]
    val_probabilities = binary_model.predict_proba(x_val)[:, 1]
    threshold = select_threshold(y_val, val_probabilities, TARGET_RECALL)
    test_start = time.perf_counter()
    test_probabilities = binary_model.predict_proba(x_test)[:, 1]
    latency_start = time.perf_counter()
    for _ in range(min(1000, len(x_test))):
        binary_model.predict_proba(x_test[_ : _ + 1])
    latency_ms = (time.perf_counter() - latency_start) * 1000 / min(1000, len(x_test))
    binary_test_at_0_5 = binary_metrics(y_test, test_probabilities, threshold=0.5)
    binary_test_metrics = binary_metrics(y_test, test_probabilities, threshold)
    binary_test_metrics["target_recall"] = TARGET_RECALL
    binary_test_metrics["recall_target_met"] = binary_test_metrics["recall"] >= TARGET_RECALL
    binary_test_metrics["test_evaluation_seconds"] = time.perf_counter() - test_start

    model_metrics = []
    for name, model in models.items():
        predictions = model.predict_proba(x_test)[:, 1]
        metrics = binary_metrics(y_test, predictions, threshold=0.5)
        model_metrics.append({"model": name, **metrics})
    comparison = summarise_models(comparison_rows)
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)

    families_train = split.train["AttackFamily"].astype(str).to_numpy()
    families_test = split.test["AttackFamily"].astype(str).to_numpy()
    multi_model, multi_names, multi_metrics, _ = _fit_multiclass(
        x_train, families_train, x_test, families_test, seed, quick
    )

    temporal_metrics = None
    if temporal:
        temporal_metrics = _temporal_stress_test(cleaned, feature_columns, seed, quick)

    # Stable version hashes training/config metadata; weights are saved below.
    created_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    version_seed = json.dumps(
        {
            "seed": seed,
            "max_rows": max_rows,
            "threshold": threshold,
            "features": preprocessor.feature_names_,
        },
        sort_keys=True,
    ).encode()
    model_version = f"2026.12.11-{hashlib.sha256(version_seed).hexdigest()[:8]}"
    metadata = {
        "artifact_version": 1,
        "model_version": model_version,
        "created_at": created_at,
        "feature_names": preprocessor.feature_names_,
        "median_fill_values": preprocessor.median_fill_values_,
        "attack_families": multi_names,
        "operating_threshold": float(threshold),
        "target_recall": TARGET_RECALL,
        "seed": int(seed),
        "training_dataset": "CICIDS2017 MachineLearningCSV",
        "sample_rows": int(len(sample)),
        "split_rows": {
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        "dropped_constant_columns": preprocessor.dropped_constant_columns_,
        "dropped_duplicate_columns": preprocessor.dropped_duplicate_columns_,
        "multiclass_classes": multi_names,
    }
    save_artifact_bundle(binary_model, multi_model, preprocessor, metadata, artifacts_dir)

    figures = save_evaluation_figures(binary_test_metrics, reports_dir / "figures")
    all_quantiles = aggregate_feature_quantiles(sample, feature_columns)
    scorer = _TrainingScorer(binary_model, multi_model, preprocessor, multi_names, threshold)
    demo = generate_demo_flows(
        500,
        scorer,
        reports_dir / "demo_flows.parquet",
        quantiles=all_quantiles,
        feature_columns=preprocessor.feature_names_,
        threshold=threshold,
        seed=seed,
    )

    metrics_payload: dict[str, Any] = {
        "dataset": {
            "name": "CICIDS2017",
            "rows_loaded": len(raw),
            "rows_after_cleaning": len(cleaned),
            "sample_rows": len(sample),
            "feature_count": len(preprocessor.feature_names_),
            "family_counts": cleaned["AttackFamily"].value_counts().to_dict(),
        },
        "split": {
            "train_rows": len(split.train),
            "validation_rows": len(split.validation),
            "test_rows": len(split.test),
            "fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        },
        "models": model_metrics,
        "model_comparison": comparison_rows,
        "binary_test": binary_test_metrics,
        "binary_test_at_0_5": binary_test_at_0_5,
        "multiclass": multi_metrics,
        "temporal_stress_test": temporal_metrics,
        "operating_threshold": float(threshold),
        "target_recall": TARGET_RECALL,
        "latency_ms_per_flow": float(latency_ms),
        "demo_flows": {"count": len(demo), "source": "synthetic_aggregate_quantiles"},
        "figures": [path.relative_to(reports_dir).as_posix() for path in figures],
        "generated_at": created_at,
        "model_version": model_version,
    }
    finalize_metrics_payload(metrics_payload)
    _json_write(reports_dir / "metrics.json", metrics_payload)

    card = _render_model_card(
        metadata, binary_test_metrics, multi_metrics, temporal_metrics, cleaned_result.stats
    )
    (reports_dir / "model_card.md").write_text(card, encoding="utf-8")
    return metrics_payload


def _render_model_card(
    metadata, binary_metrics_payload, multiclass_metrics_payload, temporal_metrics, data_stats
):
    return f"""# ThreatLens Model Card

**Model version:** `{metadata['model_version']}`  
**Author:** Asad Abbas  
**Generated:** {metadata['created_at']}

## Intended use

Analyst triage and educational evaluation of CICIDS2017-style flow records. This is a research prototype, not an autonomous blocking or production IDS.

## Model

- Binary XGBoost detector is authoritative for benign/malicious decisions.
- Attack-family XGBoost model supplies triage context only.
- Operating threshold: `{metadata['operating_threshold']:.6f}`, selected on validation data for target recall {metadata['target_recall']:.2f}.
- Training sample: {metadata['sample_rows']:,} flows, seed {metadata['seed']}.
- Feature count after preprocessing: {len(metadata['feature_names'])}.

## Binary test performance

- Recall: **{binary_metrics_payload['recall']:.4f}**
- Precision: **{binary_metrics_payload['precision']:.4f}**
- F1: **{binary_metrics_payload['f1']:.4f}**
- Macro F1: **{binary_metrics_payload['macro_f1']:.4f}**
- ROC AUC: **{binary_metrics_payload['roc_auc'] or 0:.4f}**
- PR AUC: **{binary_metrics_payload['pr_auc'] or 0:.4f}**

## Data

CICIDS2017 public benchmark. {data_stats['rows_loaded']:,} raw flows; {data_stats['duplicates_removed']:,} exact duplicates removed. Raw data is not redistributed with this repository. Demo examples are generated from aggregate feature quantiles and are not source rows.

## Limitations and risks

- CICIDS2017 is an older, controlled lab benchmark and does not represent modern production traffic or current threat prevalence.
- Randomized splits can overestimate performance on related flows; the separate Friday temporal stress test is reported in `metrics.json`.
- Rare Heartbleed and Infiltration observations are grouped into `Other` and are not reliably characterized.
- A high recall target may increase false positives; analysts must review alerts.
- SHAP explanations describe model log-odds contributions, not causality or probabilities.
- The model must not be used as the sole basis for blocking, attribution, or disciplinary action.

## Attack-family context

Multiclass macro F1: **{multiclass_metrics_payload['macro_f1']:.4f}**. Family classification is triage context and never overrides binary detection.

## Citation

Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani. "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization." ICISSP 2018.
"""


def _parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/MachineLearningCVE"))
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--max-rows", type=int, default=MAX_MODEL_ROWS)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--no-temporal", action="store_true")
    parser.add_argument(
        "--quick", action="store_true", help="Use smaller model configurations for a smoke run."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    result = train_models(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
        max_rows=args.max_rows,
        seed=args.seed,
        temporal=not args.no_temporal,
        quick=args.quick,
    )
    print(
        json.dumps(
            {
                "model_version": result["model_version"],
                "threshold": result["operating_threshold"],
                "recall": result["binary_test"]["recall"],
                "precision": result["binary_test"]["precision"],
                "macro_f1": result["binary_test"]["macro_f1"],
                "temporal": result["temporal_stress_test"] is not None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
