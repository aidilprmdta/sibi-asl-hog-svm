"""Pelatihan SVM RBF multikelas tanpa kebocoran data."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DEFAULT_MODEL_DIR = Path("outputs/models")
DEFAULT_MODEL_NAME = "svm_model.joblib"
N_SPLITS = 5


def train_svm(X_train, y_train, config: dict, signer_ids=None,
              model_dir: str | Path = DEFAULT_MODEL_DIR,
              X_refit=None, y_refit=None) -> dict:
    """Latih pipeline StandardScaler + SVC RBF dengan GridSearchCV di data latih.

    Pemilihan C dan gamma hanya memakai X_train/y_train. Bila ``signer_id``
    tersedia dengan >=2 penutur unik, CV memakai GroupKFold per penutur agar
    tidak ada kebocoran penutur; selain itu StratifiedKFold. ``X_refit`` /
    ``y_refit`` opsional untuk refit akhir pada data latih ber-augmentasi tanpa
    mengotori skor CV pemilihan parameter. File joblib berisi dict: model,
    best_params, cv_score, cv_type, seed.
    """
    seed = int(config.get("seed", 42))
    svm_cfg = config["svm"]
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", decision_function_shape="ovo",
                    probability=True, random_state=seed)),
    ])

    groups = None
    if signer_ids is not None:
        groups = np.asarray(signer_ids)
        if len(np.unique(groups)) < 2:
            groups = None  # satu penutur saja: GroupKFold tidak valid
    if groups is not None:
        cv = GroupKFold(n_splits=min(N_SPLITS, len(np.unique(groups))))
        fit_kwargs = {"groups": groups}
        cv_type = "group_kfold"
    else:
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                             random_state=seed)
        fit_kwargs = {}
        cv_type = "stratified_kfold"

    grid = GridSearchCV(
        pipeline,
        param_grid={
            "svc__C": list(svm_cfg["C_grid"]),
            "svc__gamma": list(svm_cfg["gamma_grid"]),
        },
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    grid.fit(np.asarray(X_train), np.asarray(y_train), **fit_kwargs)

    estimator = grid.best_estimator_
    if X_refit is not None:
        # Refit pada data latih ber-augmentasi; skor CV tetap dari fitur asli.
        estimator = clone(pipeline).set_params(**grid.best_params_)
        estimator.fit(np.asarray(X_refit),
                      np.asarray(y_refit if y_refit is not None else y_train))

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / DEFAULT_MODEL_NAME
    joblib.dump({
        "model": estimator,
        "best_params": grid.best_params_,
        "cv_score": float(grid.best_score_),
        "cv_type": cv_type,
        "seed": seed,
    }, model_path)
    return {
        "model": estimator,
        "best_params": grid.best_params_,
        "cv_score": float(grid.best_score_),
        "cv_type": cv_type,
        "model_path": str(model_path),
    }
