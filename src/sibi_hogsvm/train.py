"""Training pipeline: HOG features -> scaled SVC with grid search."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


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


def fit_with_grid(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None,
                  grid: dict, n_splits: int, random_state: int = 42,
                  class_weight=None, kernel: str = "rbf"):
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
