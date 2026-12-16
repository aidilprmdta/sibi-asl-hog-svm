"""Training pipeline: HOG -> StandardScaler -> SVC RBF (one-vs-one)."""
from __future__ import annotations

import json
import platform
from pathlib import Path

import cv2
import joblib
import numpy as np
import skimage
import sklearn
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import Config


def make_pipeline(prob: bool = False, random_state: int = 42,
                  class_weight=None, kernel: str = "rbf") -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel=kernel, probability=prob, random_state=random_state,
                     class_weight=class_weight)),
    ])


def make_knn_pipeline(n_neighbors: int = 5) -> Pipeline:
    """HOG + StandardScaler + KNN baseline."""
    from sklearn.neighbors import KNeighborsClassifier

    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=n_neighbors)),
    ])


def tune_knn(X: np.ndarray, y: np.ndarray, neighbors=(3, 5, 7),
             n_splits: int = 4, random_state: int = 42):
    """Grid search n_neighbors pada pipeline KNN (data latih saja)."""
    min_class_count = int(np.min(np.unique(y, return_counts=True)[1]))
    effective_splits = min(n_splits, min_class_count)
    if effective_splits < 2:
        raise ValueError(
            "Setiap kelas memerlukan minimal dua sampel untuk validasi silang."
        )
    search = GridSearchCV(
        make_knn_pipeline(),
        {"knn__n_neighbors": list(neighbors)},
        cv=StratifiedKFold(n_splits=effective_splits, shuffle=True,
                           random_state=random_state),
        scoring="f1_macro",
        n_jobs=-1,
    )
    search.fit(X, y)
    return (
        search.best_estimator_,
        int(search.best_params_["knn__n_neighbors"]),
        float(search.best_score_),
    )


def fit_with_grid(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None,
                  grid: dict, n_splits: int, random_state: int = 42,
                  class_weight=None, kernel: str = "rbf"):
    """Grid search di data latih, lalu refit probability=True di data itu juga."""
    n_groups = 0 if groups is None else len(set(groups))
    if n_groups >= 2:
        cv = GroupKFold(n_splits=min(n_splits, n_groups))
        fit_kwargs = {"groups": groups}
        splits = list(cv.split(X, y, groups))
        expected_classes = set(np.unique(y))
        if any(set(np.unique(y[train])) != expected_classes
               for train, _ in splits):
            raise ValueError(
                "GroupKFold tidak dapat mempertahankan semua kelas pada "
                "setiap fold train; tambahkan signer untuk tiap kelas."
            )
    else:
        min_class_count = int(np.min(np.unique(y, return_counts=True)[1]))
        effective_splits = min(n_splits, min_class_count)
        if effective_splits < 2:
            raise ValueError(
                "Setiap kelas memerlukan minimal dua sampel untuk validasi silang."
            )
        cv = StratifiedKFold(n_splits=effective_splits, shuffle=True,
                             random_state=random_state)
        fit_kwargs = {}
    param_grid = {"svc__C": grid["C"], "svc__gamma": grid["gamma"]}
    gs = GridSearchCV(make_pipeline(
                          prob=False,
                          random_state=random_state,
                          class_weight=class_weight,
                          kernel=kernel,
                      ),
                      param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(X, y, **fit_kwargs)
    best = make_pipeline(
        prob=True,
        random_state=random_state,
        class_weight=class_weight,
        kernel=kernel,
    )
    best.set_params(svc__C=gs.best_params_["svc__C"],
                    svc__gamma=gs.best_params_["svc__gamma"])
    best.fit(X, y)
    return best, gs.best_params_, gs.best_score_


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    cfg: Config,
    output_dir: str | Path | None = None,
    metrics: dict | None = None,
):
    """Latih dengan grid search lalu simpan artefak model.

    Mengembalikan (model, best_params, cv_macro_f1, output_dir).
    """
    model, best_params, cv_score = fit_with_grid(
        X, y, groups, cfg.svm.grid, cfg.split.inner_cv_splits, cfg.seed,
        cfg.svm.class_weight, kernel=cfg.svm.kernel,
    )
    summary = dict(metrics or {})
    summary.setdefault("cv_macro_f1", float(cv_score))
    summary.setdefault("best_params", best_params)
    summary.setdefault("trained_samples", len(y))
    summary.setdefault("trained_on", list(cfg.serve.trained_on))
    summary.setdefault("augmentation", cfg.augmentation.model_dump())
    output = Path(
        output_dir if output_dir is not None
        else Path("artifacts/models") / cfg.serve.model_id
    )
    save_artifacts(output, model, cfg, best_params, summary)
    return model, best_params, float(cv_score), output


def save_artifacts(
    output_dir: str | Path,
    model,
    cfg: Config,
    best_params: dict,
    metrics: dict,
) -> Path:
    """Tulis model.joblib, config.json (parameter lengkap + seed), metrics.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    payload = {
        "model_id": cfg.serve.model_id,
        "seed": cfg.seed,
        "versions": _versions(),
        "labels": cfg.labels,
        "preprocess": cfg.preprocess.model_dump(),
        "hog": cfg.hog.model_dump(),
        "svm": {
            "kernel": cfg.svm.kernel,
            "class_weight": cfg.svm.class_weight,
            "best_params": best_params,
        },
        "augmentation": cfg.augmentation.model_dump(),
        "trained_on": list(cfg.serve.trained_on),
        "trained_samples": metrics.get("trained_samples"),
        "cv_macro_f1": metrics.get("cv_macro_f1"),
        "config": cfg.model_dump(),
    }
    (out / "config.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out


def _versions() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scikit_image": skimage.__version__,
        "scikit_learn": sklearn.__version__,
    }

