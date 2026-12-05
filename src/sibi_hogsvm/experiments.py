"""Experiment runners and results CSV reporting."""
from __future__ import annotations

import csv
import hashlib
import json
import time
import uuid
from pathlib import Path

import numpy as np

from .evaluate import classification_metrics


def config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def append_results_row(
    report_path: str | Path,
    *,
    dataset: str,
    scenario: str,
    config: dict,
    accuracy: float,
    macro_f1: float,
    top3_accuracy: float | None,
    mean_ms: float,
    p95_ms: float,
    seed: int,
) -> str:
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    fieldnames = [
        "run_id", "dataset", "scenario", "config_hash", "accuracy",
        "macro_f1", "top3_accuracy", "mean_ms", "p95_ms", "seed",
    ]
    exists = path.is_file()
    if exists:
        with path.open("r", encoding="utf-8", newline="") as fh:
            existing_fields = next(csv.reader(fh), [])
        if existing_fields != fieldnames:
            raise ValueError(
                f"Header tidak sesuai pada laporan hasil: {path}"
            )
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "run_id": run_id,
            "dataset": dataset,
            "scenario": scenario,
            "config_hash": config_hash(config),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "top3_accuracy": top3_accuracy,
            "mean_ms": mean_ms,
            "p95_ms": p95_ms,
            "seed": seed,
        })
    return run_id


def cross_dataset_metrics(model, X_train, y_train, X_test, y_test,
                          labels: list[str] | None = None,
                          fit: bool = True) -> dict:
    if fit:
        model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    metrics = classification_metrics(
        y_test, prediction, labels=labels
    )
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)
        classes = list(model.classes_)
        top = np.argsort(scores, axis=1)[:, ::-1][:, :3]
        metrics["top3_accuracy"] = sum(
            y_test[i] in {classes[index] for index in top[i]}
            for i in range(len(y_test))
        ) / len(y_test)
    else:
        metrics["top3_accuracy"] = None
    return metrics
