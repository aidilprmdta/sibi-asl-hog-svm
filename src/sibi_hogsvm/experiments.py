"""Experiment runners and results CSV reporting."""
from __future__ import annotations

import csv
import hashlib
import json
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import Config
from .data.splits import random_stratified_split
from .evaluate import benchmark_predict, classification_metrics, evaluate_predictions
from .features import extract_hog
from .preprocess import preprocess_image
from .train import fit_with_grid, tune_knn

ABLATION_CHANGES = (
    ("pixels_per_cell_4", {"pixels_per_cell": [4, 4]}),
    ("pixels_per_cell_16", {"pixels_per_cell": [16, 16]}),
    ("orientations_12", {"orientations": 12}),
    ("block_norm_l1", {"block_norm": "L1"}),
)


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


def ablation_variants(
    cfg: Config,
    ablation_path: str | Path = "configs/ablation_hog.yaml",
) -> list[tuple[str, Config]]:
    """Varian ablasi HOG: pixels_per_cell, orientations, block_norm."""
    variants: list[tuple[str, Config]] = []
    for name, changes in ABLATION_CHANGES:
        variant = cfg.model_copy(deep=True)
        for key, value in changes.items():
            setattr(variant.hog, key, value)
        variants.append((name, variant))
    path = Path(ablation_path)
    if path.is_file():
        variant = cfg.model_copy(deep=True)
        variant.hog = Config.from_yaml(path).hog
        variants.append(("ablation_hog", variant))
    return variants


def frame_features(
    df: pd.DataFrame, cfg: Config
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Hitung fitur HOG untuk setiap baris manifest (split DataFrame)."""
    features = []
    for path in df["path"]:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Gambar tidak dapat dibaca: {path}")
        features.append(
            extract_hog(preprocess_image(image, cfg.preprocess), cfg.hog)
        )
    groups = df["signer_id"].to_numpy() if "signer_id" in df else None
    return (
        np.asarray(features, dtype=np.float32),
        df["label"].to_numpy(),
        groups,
    )


def run_ablation(
    df: pd.DataFrame,
    cfg: Config,
    *,
    variants: list[tuple[str, Config]] | None = None,
    loader=frame_features,
    results_path: str | Path = "artifacts/reports/results.csv",
    dataset: str = "synthetic",
) -> list[dict]:
    """Latih dan evaluasi setiap varian HOG pada split acak yang sama."""
    variant_list = variants if variants is not None else ablation_variants(cfg)
    train_df, test_df = random_stratified_split(
        df, cfg.split.test_size, cfg.seed
    )
    outcomes = []
    for name, variant_cfg in variant_list:
        X_train, y_train, train_groups = loader(train_df, variant_cfg)
        X_test, y_test, _ = loader(test_df, variant_cfg)
        model, best_params, cv_score = fit_with_grid(
            X_train, y_train, train_groups, variant_cfg.svm.grid,
            variant_cfg.split.inner_cv_splits, variant_cfg.seed,
            variant_cfg.svm.class_weight, kernel=variant_cfg.svm.kernel,
        )
        prediction = model.predict(X_test)
        metrics = evaluate_predictions(
            y_test, prediction, model.predict_proba(X_test),
            model.classes_, labels=variant_cfg.labels,
        )
        metrics.update(benchmark_predict(model.predict, X_test, repeats=1))
        metrics.update({
            "variant": name,
            "best_params": best_params,
            "cv_macro_f1": float(cv_score),
        })
        append_results_row(
            results_path,
            dataset=dataset,
            scenario=f"ablation_{name}",
            config={
                "hog": variant_cfg.hog.model_dump(),
                "svm": {
                    "kernel": variant_cfg.svm.kernel,
                    "best_params": best_params,
                },
            },
            accuracy=metrics["accuracy"],
            macro_f1=metrics["macro_f1"],
            top3_accuracy=metrics["top3_accuracy"],
            mean_ms=metrics["mean_ms"],
            p95_ms=metrics["p95_ms"],
            seed=variant_cfg.seed,
        )
        outcomes.append(metrics)
    return outcomes


def run_knn_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Config,
    *,
    loader=frame_features,
    neighbors=(3, 5, 7),
) -> dict:
    """Baseline HOG+KNN dengan tuning n_neighbors pada split yang sama."""
    X_train, y_train, _ = loader(train_df, cfg)
    X_test, y_test, _ = loader(test_df, cfg)
    model, best_neighbors, cv_score = tune_knn(
        X_train, y_train, neighbors, cfg.split.inner_cv_splits, cfg.seed
    )
    metrics = evaluate_predictions(
        y_test, model.predict(X_test), model.predict_proba(X_test),
        model.classes_, labels=cfg.labels,
    )
    metrics.update(benchmark_predict(model.predict, X_test, repeats=1))
    metrics.update({
        "best_neighbors": best_neighbors,
        "cv_macro_f1": float(cv_score),
    })
    return metrics
