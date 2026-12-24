"""Eksperimen Tahap 3: DummyClassifier, KNN, SVM (HOG ± PCA) pada S1 dan S3.

Sumber konfigurasi: configs/default.yaml (satu-satunya).
Protokol: 5 fold, seed 42. S1 = StratifiedKFold; S3 = custom greedy
grouped stratified 5-fold (grup near-duplicate terverifikasi, bukan
StratifiedGroupKFold sklearn). Scaler + PCA di dalam Pipeline, hanya fit
di training fold. Tidak ada tuning hyperparameter.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sibi_hogsvm.config import Config
from sibi_hogsvm.train import make_knn_pipeline

SEED = 42
N_SPLITS = 5


def load_folds(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return paths, labels, fold_S1, fold_S3 from assignment CSV."""
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    paths = np.array([r["image_path"] for r in rows])
    labels = np.array([r["label"] for r in rows])
    f1 = np.array([int(r["fold_S1"]) for r in rows])
    f3 = np.array([int(r["fold_S3"]) for r in rows])
    return paths, labels, f1, f3


def build_model(model_name: str, use_pca: bool) -> Pipeline:
    """Pipeline: StandardScaler -> [PCA] -> classifier (fit di train saja)."""
    steps: list[tuple] = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
    if model_name == "dummy":
        steps.append(("dummy", DummyClassifier(strategy="most_frequent",
                                               random_state=SEED)))
    elif model_name == "knn":
        steps.append(("knn", _knn_estimator()))
    elif model_name == "svm":
        steps.append(("svc", SVC(kernel="rbf", probability=True,
                                 random_state=SEED)))
    else:
        raise ValueError(model_name)
    return Pipeline(steps)


def _knn_estimator():
    from sklearn.neighbors import KNeighborsClassifier
    return KNeighborsClassifier(n_neighbors=5)


def evaluate_fold(model: Pipeline, X_train: np.ndarray, y_train: np.ndarray,
                  X_val: np.ndarray, y_val: np.ndarray,
                  classes: np.ndarray) -> dict:
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = model.predict(X_val)
    infer_time = time.perf_counter() - t0
    result = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "macro_precision": float(precision_score(y_val, y_pred,
                                                 average="macro",
                                                 zero_division=0)),
        "macro_recall": float(recall_score(y_val, y_pred, average="macro",
                                           zero_division=0)),
        "macro_f1": float(f1_score(y_val, y_pred, average="macro",
                                   zero_division=0)),
        "train_seconds": round(train_time, 2),
        "infer_seconds": round(infer_time, 3),
        "confusion_matrix": confusion_matrix(y_val, y_pred,
                                             labels=classes).tolist(),
    }
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_val)
        if proba.shape[1] == len(classes):
            y_bin = np.zeros_like(proba)
            for i, c in enumerate(classes):
                y_bin[:, i] = (y_val == c)
            if len(classes) == 2:
                result["roc_auc_ovr"] = float(roc_auc_score(y_val, proba[:, 1]))
                result["pr_auc_ovr"] = float(average_precision_score(y_bin, proba))
            else:
                result["roc_auc_ovr"] = float(roc_auc_score(
                    y_bin, proba, average="macro"))
                result["pr_auc_ovr"] = float(average_precision_score(
                    y_bin, proba, average="macro"))
    if "pca" in model.named_steps:
        result["pca_components"] = int(model.named_steps["pca"].n_components_)
    result["train_accuracy"] = float(accuracy_score(
        y_train, model.predict(X_train)))
    return result


def run_scenario(name: str, fold_ids: np.ndarray, X: np.ndarray,
                 y: np.ndarray, classes: np.ndarray,
                 model_name: str, use_pca: bool) -> dict:
    fold_results = []
    for fold in range(1, N_SPLITS + 1):
        va = fold_ids == fold
        tr = ~va
        model = build_model(model_name, use_pca)
        res = evaluate_fold(model, X[tr], y[tr], X[va], y[va], classes)
        res["fold"] = fold
        fold_results.append(res)
    agg = {
        "scenario": name,
        "model": model_name,
        "pca": use_pca,
        "pca_components": fold_results[0].get("pca_components"),
        "n_features_in": int(X.shape[1]),
        "n_features_out": (fold_results[0].get("pca_components")
                           if use_pca else int(X.shape[1])),
        "mean_accuracy": float(np.mean([r["accuracy"] for r in fold_results])),
        "std_accuracy": float(np.std([r["accuracy"] for r in fold_results])),
        "mean_macro_f1": float(np.mean([r["macro_f1"] for r in fold_results])),
        "mean_macro_precision": float(np.mean(
            [r["macro_precision"] for r in fold_results])),
        "mean_macro_recall": float(np.mean(
            [r["macro_recall"] for r in fold_results])),
        "mean_train_seconds": float(np.mean(
            [r["train_seconds"] for r in fold_results])),
        "mean_infer_seconds": float(np.mean(
            [r["infer_seconds"] for r in fold_results])),
        "mean_train_accuracy": float(np.mean(
            [r["train_accuracy"] for r in fold_results])),
    }
    for key in ("roc_auc_ovr", "pr_auc_ovr"):
        vals = [r[key] for r in fold_results if key in r]
        if len(vals) == N_SPLITS:
            agg[f"mean_{key}"] = float(np.mean(vals))
    # aggregate confusion matrix over folds
    cm = np.sum([r["confusion_matrix"] for r in fold_results], axis=0)
    agg["confusion_matrix_sum"] = cm.tolist()
    return {"summary": agg, "folds": fold_results}


def error_analysis(model_name: str, use_pca: bool, fold_ids: np.ndarray,
                   X: np.ndarray, y: np.ndarray, paths: np.ndarray,
                   classes: np.ndarray, top_n: int = 8) -> list[dict]:
    """Kumpulkan prediksi salah dari semua fold dengan confidence."""
    mistakes = []
    for fold in range(1, N_SPLITS + 1):
        va = fold_ids == fold
        tr = ~va
        model = build_model(model_name, use_pca)
        model.fit(X[tr], y[tr])
        proba = model.predict_proba(X[va])
        pred_idx = proba.argmax(axis=1)
        conf = proba[np.arange(len(pred_idx)), pred_idx]
        for i, idx in enumerate(np.where(va)[0]):
            if y[idx] != classes[pred_idx[i]]:
                mistakes.append({
                    "path": str(paths[idx]),
                    "true": str(y[idx]),
                    "predicted": str(classes[pred_idx[i]]),
                    "confidence": round(float(conf[i]), 4),
                })
    mistakes.sort(key=lambda m: m["confidence"])
    return mistakes[:top_n]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--feature-cache", type=Path,
                        default=Path("data/processed/hog_features/hog_64_890252690d82_X.npy"))
    parser.add_argument("--label-cache", type=Path,
                        default=Path("data/processed/hog_features/hog_64_890252690d82_y.npy"))
    parser.add_argument("--fold-csv", type=Path,
                        default=Path("artifacts/reports/sibili2_fold_assignments.csv"))
    parser.add_argument("--report", type=Path,
                        default=Path("artifacts/reports/sibili2_stage3_results.json"))
    parser.add_argument("--models", default="dummy,knn,svm")
    parser.add_argument("--pca", default="true,false")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    X = np.load(args.feature_cache)
    y_cache = np.load(args.label_cache, allow_pickle=False)
    paths, labels_from_csv, f1, f3 = load_folds(args.fold_csv)
    assert len(X) == len(paths) == len(y_cache), (
        f"panjang tidak cocok: X={len(X)}, paths={len(paths)}, "
        f"y={len(y_cache)}")
    assert list(labels_from_csv) == list(y_cache), "label cache != fold csv"
    classes = np.array(cfg.labels)
    assert set(y_cache) == set(classes), "label di luar 24 kelas resmi"

    models = [m.strip() for m in args.models.split(",")]
    pca_opts = [p.strip().lower() == "true" for p in args.pca.split(",")]
    results = {"config": args.config, "seed": SEED, "n_splits": N_SPLITS,
               "n_features": int(X.shape[1]), "n_samples": int(X.shape[0]),
               "scenarios": []}
    for model_name in models:
        for use_pca in pca_opts:
            for scenario, folds in (("S1", f1), ("S3", f3)):
                label = f"{scenario}_{model_name}{'_pca' if use_pca else ''}"
                print(f"=== {label} ===", flush=True)
                out = run_scenario(label, folds, X, y_cache, classes,
                                   model_name, use_pca)
                s = out["summary"]
                print(f"  acc={s['mean_accuracy']:.4f}±{s['std_accuracy']:.4f} "
                      f"f1={s['mean_macro_f1']:.4f} "
                      f"train={s['mean_train_seconds']:.1f}s "
                      f"infer={s['mean_infer_seconds']:.3f}s", flush=True)
                results["scenarios"].append(out)
    # error analysis untuk SVM tanpa PCA pada S3
    results["error_analysis_s3_svm"] = error_analysis(
        "svm", False, f3, X, y_cache, paths, classes)
    args.report.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
