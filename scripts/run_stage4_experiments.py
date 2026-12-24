"""Tahap 4: eksperimen model pada S3 konservatif (StratifiedGroupKFold seed 42).

Pipeline: StandardScaler -> [PCA 95%] -> classifier, fit hanya di training
fold. Model: dummy (most_frequent), knn (k=5, distance, euclidean),
linear SVM (C=1, class_weight=balanced), rbf SVM (C=1, gamma=scale,
class_weight=balanced), rbf SVM + PCA 95%.
Output baru di artifacts/reports/stage4/.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import skimage
import sklearn
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sibi_hogsvm.config import Config

SEED = 42
N_FOLDS = 5
STAGE = "stage4"

R = ROOT / "artifacts" / "reports"
OUT = ROOT / "artifacts" / "reports" / "stage4_reproducibility"
OUT.mkdir(parents=True, exist_ok=True)

cfg = Config.from_yaml("configs/default.yaml")
CLASSES = np.array(cfg.labels)
X = np.load(ROOT / "data/processed/hog_features/hog_64_890252690d82_X.npy")
y_cache = np.load(ROOT / "data/processed/hog_features/hog_64_890252690d82_y.npy")

folds = json.loads((R / "sibi2_stage35_fold_assignments.json")
                   .read_text(encoding="utf-8"))
assign = folds["assignments"]
paths = [a["image_path"] for a in assign]
labels = np.array([a["label"] for a in assign])
s3_folds = np.array([a["s3_fold"] for a in assign])
s1_folds = np.array([a["s1_fold"] for a in assign])
groups = np.array([a["group_id"] for a in assign])

assert len(X) == len(labels) == len(paths) == 1440
assert list(y_cache) == list(labels), "cache label != assignment"
assert set(labels) == set(CLASSES)

print("X:", X.shape, "classes:", len(CLASSES))
print("S3 fold counts:", dict(Counter(s3_folds.tolist())))


def build_model(name: str) -> Pipeline:
    steps = [("scaler", StandardScaler())]
    if name == "dummy":
        steps.append(("clf", DummyClassifier(strategy="most_frequent",
                                             random_state=SEED)))
    elif name == "knn":
        steps.append(("clf", KNeighborsClassifier(
            n_neighbors=5, weights="distance", metric="euclidean")))
    elif name == "linear_svm":
        steps.append(("clf", LinearSVC(
            C=1.0, class_weight="balanced", random_state=SEED, max_iter=5000)))
    elif name == "rbf_svm":
        steps.append(("clf", SVC(
            kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
            probability=True, random_state=SEED)))
    elif name == "rbf_svm_pca":
        steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
        steps.append(("clf", SVC(
            kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
            probability=True, random_state=SEED)))
    else:
        raise ValueError(name)
    return Pipeline(steps)


MODELS = ["dummy", "knn", "linear_svm", "rbf_svm", "rbf_svm_pca"]


def evaluate(fold_ids: np.ndarray, model_name: str,
             scenario: str) -> dict:
    """Run 5-fold CV for one model. Returns per-fold + pooled OOF results."""
    oof_pred = np.empty(len(labels), dtype=object)
    oof_true = labels.copy()
    oof_proba = None
    folds_out = []
    has_proba = model_name in ("dummy", "knn", "rbf_svm", "rbf_svm_pca")

    for fold in range(N_FOLDS):
        va = fold_ids == fold
        tr = ~va
        model = build_model(model_name)
        t0 = time.perf_counter()
        model.fit(X[tr], labels[tr])
        fit_t = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred = model.predict(X[va])
        pred_t = time.perf_counter() - t0
        oof_pred[va] = y_pred

        fold_res = {
            "fold": fold,
            "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "accuracy": float(accuracy_score(labels[va], y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(labels[va],
                                                               y_pred)),
            "macro_precision": float(precision_score(
                labels[va], y_pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(
                labels[va], y_pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(labels[va], y_pred, average="macro",
                                       zero_division=0)),
            "fit_seconds": round(fit_t, 3),
            "predict_seconds": round(pred_t, 3),
        }

        if has_proba:
            proba = model.predict_proba(X[va])
            if oof_proba is None:
                oof_proba = np.full((len(labels), len(CLASSES)), np.nan)
            cols = model.classes_
            for j, c in enumerate(cols):
                k = int(np.where(CLASSES == c)[0][0])
                oof_proba[va, k] = proba[:, j]

        folds_out.append(fold_res)
        print(f"  [{scenario}/{model_name}] fold {fold}: "
              f"acc={fold_res['accuracy']:.4f} f1={fold_res['macro_f1']:.4f} "
              f"fit={fit_t:.1f}s", flush=True)

    metrics = {}
    for key in ("accuracy", "balanced_accuracy", "macro_precision",
                "macro_recall", "macro_f1"):
        vals = [f[key] for f in folds_out]
        metrics[f"mean_{key}"] = round(float(np.mean(vals)), 4)
        metrics[f"std_{key}"] = round(float(np.std(vals)), 4)

    pooled = {
        "accuracy": float(accuracy_score(oof_true, oof_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(oof_true,
                                                           oof_pred)),
        "macro_precision": float(precision_score(
            oof_true, oof_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(
            oof_true, oof_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(oof_true, oof_pred, average="macro",
                                   zero_division=0)),
    }
    cm = confusion_matrix(oof_true, oof_pred, labels=CLASSES).tolist()

    if oof_proba is not None and not np.isnan(oof_proba).any():
        y_bin = label_binarize(oof_true, classes=CLASSES)
        try:
            pooled["roc_auc_macro_ovr"] = float(roc_auc_score(
                y_bin, oof_proba, average="macro"))
            pooled["pr_auc_macro_ovr"] = float(average_precision_score(
                y_bin, oof_proba, average="macro"))
        except ValueError as exc:
            pooled["roc_auc_macro_ovr"] = None
            pooled["pr_auc_macro_ovr"] = None
            pooled["auc_error"] = str(exc)
    else:
        pooled["roc_auc_macro_ovr"] = None
        pooled["pr_auc_macro_ovr"] = None

    return {
        "model": model_name, "scenario": scenario,
        "fold_metrics": folds_out,
        "mean_std": metrics,
        "pooled_oof": pooled,
        "confusion_matrix": cm,
        "confusion_labels": CLASSES.tolist(),
        "_oof_pred": oof_pred.tolist(),
        "_oof_true": oof_true.tolist(),
    }


results = {"seed": SEED, "n_folds": N_FOLDS,
           "hog_config": cfg.hog.model_dump(),
           "preprocess": cfg.preprocess.model_dump(),
           "feature_shape": list(X.shape),
           "fold_assignment": "sibi2_stage35_fold_assignments.json",
           "scenario_S3": "StratifiedGroupKFold 5-fold seed 42, "
                          "conservative groups (98 strong + 4 cross-class)",
           "scenario_S1": "StratifiedKFold 5-fold seed 42 (leaky, "
                          "analisis tambahan saja)",
           "models": {}}

t_start = time.perf_counter()

# ===== D. S3 utama =====
print("=== S3 (utama) ===", flush=True)
s3_results = {}
for name in MODELS:
    print(f"--- {name} ---", flush=True)
    s3_results[name] = evaluate(s3_folds, name, "S3")

# ===== F. S1 analisis tambahan (rbf_svm saja) =====
print("=== S1 (tambahan, leaky) ===", flush=True)
s1_results = {"rbf_svm": evaluate(s1_folds, "rbf_svm", "S1")}

total_seconds = time.perf_counter() - t_start


def strip_oof(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


results["models"]["S3"] = {k: strip_oof(v) for k, v in s3_results.items()}
results["models"]["S1_additional_leaky"] = {
    k: strip_oof(v) for k, v in s1_results.items()}

env = {
    "python": sys.version,
    "platform": platform.platform(),
    "sklearn": sklearn.__version__,
    "skimage": skimage.__version__,
    "cv2": cv2.__version__,
    "numpy": np.__version__,
    "seed": SEED,
    "total_seconds": round(total_seconds, 1),
}
results["environment"] = env
(OUT / "stage4_summary.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

oof_export = {"paths": paths, "groups": groups.tolist(),
              "s3_fold": s3_folds.tolist()}
for name in MODELS:
    oof_export[f"true_{name}"] = s3_results[name]["_oof_true"]
    oof_export[f"pred_{name}"] = s3_results[name]["_oof_pred"]
(OUT / "stage4_oof_predictions.json").write_text(
    json.dumps(oof_export, ensure_ascii=False), encoding="utf-8")

for name in MODELS:
    (OUT / f"stage4_confusion_{name}.json").write_text(
        json.dumps({"labels": CLASSES.tolist(),
                    "matrix": s3_results[name]["confusion_matrix"]},
                   indent=1, ensure_ascii=False), encoding="utf-8")

print("DONE")
print(json.dumps({n: s3_results[n]["pooled_oof"] for n in MODELS},
                 indent=2, ensure_ascii=False))
print(json.dumps({"s1_rbf_svm": s1_results["rbf_svm"]["pooled_oof"],
                  "s1_mean_f1": s1_results["rbf_svm"]["mean_std"]["mean_macro_f1"]},
                 indent=2, ensure_ascii=False))
