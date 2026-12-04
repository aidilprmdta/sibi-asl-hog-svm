"""Training pipeline: HOG features -> scaled SVC with grid search."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_pipeline(prob: bool = False, random_state: int = 42,
                  class_weight=None) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", probability=prob, random_state=random_state,
                     class_weight=class_weight)),
    ])


def fit_with_grid(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None,
                  grid: dict, n_splits: int, random_state: int = 42,
                  class_weight=None):
    n_groups = 0 if groups is None else len(set(groups))
    if n_groups >= 2:
        cv = GroupKFold(n_splits=min(n_splits, n_groups))
        fit_kwargs = {"groups": groups}
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                             random_state=random_state)
        fit_kwargs = {}
    param_grid = {"svc__C": grid["C"], "svc__gamma": grid["gamma"]}
    gs = GridSearchCV(make_pipeline(prob=False, random_state=random_state,
                                    class_weight=class_weight),
                      param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(X, y, **fit_kwargs)
    best = make_pipeline(prob=True, random_state=random_state,
                         class_weight=class_weight)
    best.set_params(svc__C=gs.best_params_["svc__C"],
                    svc__gamma=gs.best_params_["svc__gamma"])
    best.fit(X, y)
    return best, gs.best_params_, gs.best_score_
