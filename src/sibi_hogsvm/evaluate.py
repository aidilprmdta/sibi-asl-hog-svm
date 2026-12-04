"""Core classification metrics and experiment reporting."""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | list[int] | None = None,
) -> dict:
    cm_labels = labels
    cm = confusion_matrix(y_true, y_pred, labels=cm_labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "confusion_matrix": cm.tolist(),
    }


def topk_accuracy(scores: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    top = np.argsort(scores, axis=1)[:, ::-1][:, :k]
    return float(np.mean([y_true[i] in top[i] for i in range(len(y_true))]))


def similar_sign_mistakes(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[dict]:
    pairs = Counter((int(a), int(b)) for a, b in zip(y_true, y_pred) if a != b)
    total = sum(pairs.values())
    return [
        {"true": true, "predicted": pred, "count": count,
         "percent": round(count / total * 100, 2) if total else 0.0}
        for (true, pred), count in pairs.most_common()
    ]
