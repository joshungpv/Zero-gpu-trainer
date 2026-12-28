"""LOCKED final evaluation on the hold-out test set.

Agents must not change `compute_metrics`, `METRICS` semantics or
`run_final_evaluation` unless the user explicitly asks (see AGENTS.md).
The test split is touched exactly once per run, here, after tuning.
"""
from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn import metrics as skm

HISTORY_COLUMNS = [
    "timestamp", "run_id", "project", "task_type", "model_family", "primary_metric",
    "test_score", "val_score", "n_trials", "best_trial", "split_fingerprint",
    "best_params", "metrics_path",
]


def _rmse(y, p, _proba=None):
    return float(math.sqrt(skm.mean_squared_error(y, p)))


def _roc_auc(y, _p, proba):
    if proba is None:
        return float("nan")
    proba = np.asarray(proba)
    if proba.ndim == 2 and proba.shape[1] == 2:
        return float(skm.roc_auc_score(y, proba[:, 1]))
    if proba.ndim == 2:
        return float(skm.roc_auc_score(y, proba, multi_class="ovr", average="macro"))
    return float(skm.roc_auc_score(y, proba))


def _log_loss(y, _p, proba):
    if proba is None:
        return float("nan")
    proba = np.asarray(proba)
    labels = list(range(proba.shape[1])) if proba.ndim == 2 else None
    return float(skm.log_loss(y, proba, labels=labels))


METRICS: dict[str, dict[str, Any]] = {
    # classification
    "accuracy": {"kind": "classification", "direction": "maximize",
                 "fn": lambda y, p, _=None: float(skm.accuracy_score(y, p))},
    "f1_macro": {"kind": "classification", "direction": "maximize",
                 "fn": lambda y, p, _=None: float(skm.f1_score(y, p, average="macro"))},
    "f1_weighted": {"kind": "classification", "direction": "maximize",
                    "fn": lambda y, p, _=None: float(skm.f1_score(y, p, average="weighted"))},
    "balanced_accuracy": {"kind": "classification", "direction": "maximize",
                          "fn": lambda y, p, _=None: float(skm.balanced_accuracy_score(y, p))},
    "roc_auc": {"kind": "classification", "direction": "maximize", "fn": _roc_auc},
    "log_loss": {"kind": "classification", "direction": "minimize", "fn": _log_loss},
    # regression
    "rmse": {"kind": "regression", "direction": "minimize", "fn": _rmse},
    "mae": {"kind": "regression", "direction": "minimize",
            "fn": lambda y, p, _=None: float(skm.mean_absolute_error(y, p))},
    "r2": {"kind": "regression", "direction": "maximize",
           "fn": lambda y, p, _=None: float(skm.r2_score(y, p))},
    "mape": {"kind": "regression", "direction": "minimize",
             "fn": lambda y, p, _=None: float(skm.mean_absolute_percentage_error(y, p))},
    # object detection (computed by Ultralytics in src/detection.py)
    "map50_95": {"kind": "detection", "direction": "maximize", "fn": None},
    "map50": {"kind": "detection", "direction": "maximize", "fn": None},
}

DEFAULT_REPORT = {
    "classification": ["accuracy", "f1_macro", "balanced_accuracy", "roc_auc", "log_loss"],
    "regression": ["rmse", "mae", "r2"],
    "detection": ["map50_95", "map50", "precision", "recall"],
}


def metric_direction(name: str) -> str:
    return METRICS[name]["direction"]


def score(name: str, y_true, y_pred, y_proba=None) -> float:
    fn: Callable = METRICS[name]["fn"]
    try:
        return fn(y_true, y_pred, y_proba)
    except ValueError:
        return float("nan")


def compute_metrics(task_kind: str, y_true, y_pred, y_proba=None,
                    primary: str | None = None, extra: list[str] | None = None) -> dict[str, float]:
    names = list(DEFAULT_REPORT[task_kind])
    for name in [primary, *(extra or [])]:
        if name and name not in names:
            names.append(name)
    return {n: score(n, y_true, y_pred, y_proba) for n in names if METRICS[n]["kind"] == task_kind}


def task_kind(cfg: dict) -> str:
    return {"regression": "regression", "object_detection": "detection"}.get(cfg["task"]["type"],
                                                                            "classification")


def append_history(row: dict, paths: list[Path]) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(row)


def run_final_evaluation(cfg: dict, data_dir: str | None = None, run_id: str | None = None,
                         local_history: bool = True) -> dict:
    """Evaluate the best tuned model on the hold-out test split (LOCKED)."""
    from .config import HISTORY_PATH
    from .data_loader import load_splits
    from .train import load_model

    drive_root = Path(cfg["paths"]["drive_root"])
    best_dir = drive_root / "best"
    best_info_path = best_dir / "best_trial.json"
    if not best_info_path.exists():
        raise FileNotFoundError(f"No tuned model found at {best_dir}. Run `zgpu tune` first.")
    best_info = json.loads(best_info_path.read_text(encoding="utf-8"))

    kind = task_kind(cfg)
    primary = cfg["task"]["primary_metric"]
    data_dir = data_dir or cfg["paths"]["local_data"]
    if kind == "detection":
        from .detection import evaluate_detection, prepare_detection

        prep = prepare_detection(cfg, data_dir)
        fingerprint, n_test = prep.fingerprint, prep.counts["test"]
    else:
        splits = load_splits(cfg, data_dir)
        fingerprint, n_test = splits.fingerprint, len(splits.test)
    if best_info.get("split_fingerprint") and best_info["split_fingerprint"] != fingerprint:
        raise RuntimeError(
            "Split fingerprint changed since tuning (data or split config changed). "
            "Refusing to evaluate: this would leak or mismatch the hold-out set."
        )

    if kind == "detection":
        results = evaluate_detection(cfg, best_dir / "model" / "best.pt", prep)
    else:
        model = load_model(best_dir / "model")
        y_pred, y_proba = model.predict(splits.test)
        y_true = splits.y(splits.test)
        results = compute_metrics(kind, y_true, y_pred, y_proba, primary,
                                  cfg.get("evaluation", {}).get("metrics"))

    run_id = run_id or os.environ.get("ZGPU_RUN_ID") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = drive_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "project": cfg["project"]["name"],
        "task_type": cfg["task"]["type"],
        "model_family": cfg["model"]["family"],
        "primary_metric": primary,
        "test_score": results.get(primary),
        "val_score": best_info.get("value"),
        "test_metrics": results,
        "n_test": int(n_test),
        "best_trial": best_info.get("number"),
        "best_params": best_info.get("params", {}),
        "split_fingerprint": fingerprint,
        "best_model_path": str(best_dir / "model"),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (drive_root / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                             encoding="utf-8")

    row = {
        "timestamp": payload["evaluated_at"], "run_id": run_id, "project": payload["project"],
        "task_type": payload["task_type"], "model_family": payload["model_family"],
        "primary_metric": primary, "test_score": payload["test_score"],
        "val_score": payload["val_score"], "n_trials": best_info.get("n_trials"),
        "best_trial": payload["best_trial"], "split_fingerprint": fingerprint,
        "best_params": json.dumps(payload["best_params"], ensure_ascii=False),
        "metrics_path": str(metrics_path),
    }
    targets = [drive_root / "logs" / "experiment_history.csv"]
    if local_history and Path(HISTORY_PATH).parent.exists():
        targets.append(Path(HISTORY_PATH))
    append_history(row, targets)
    return payload
