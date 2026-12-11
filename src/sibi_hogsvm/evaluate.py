"""Core classification metrics and experiment reporting."""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Pasangan huruf SIBI/ASL yang sering tertukar (PRD R11).
SIMILAR_LETTER_PAIRS = (
    ("A", "E"),
    ("E", "M"),
    ("M", "N"),
    ("N", "S"),
    ("S", "T"),
    ("R", "U"),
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
    if scores.ndim != 2 or len(scores) != len(y_true):
        raise ValueError("scores harus 2D dan jumlah baris harus sama dengan y_true")
    if not 1 <= k <= scores.shape[1]:
        raise ValueError("k harus antara 1 dan jumlah kelas")
    top = np.argsort(scores, axis=1)[:, ::-1][:, :k]
    return float(np.mean([y_true[i] in top[i] for i in range(len(y_true))]))


def topk_label_accuracy(
    scores: np.ndarray,
    y_true: np.ndarray,
    classes: np.ndarray,
    k: int = 3,
) -> float:
    if scores.ndim != 2 or len(scores) != len(y_true):
        raise ValueError("scores harus 2D dan jumlah baris harus sama dengan y_true")
    if scores.shape[1] != len(classes) or not 1 <= k <= len(classes):
        raise ValueError("dimensi scores/classes atau nilai k tidak valid")
    top = np.argsort(scores, axis=1)[:, ::-1][:, :k]
    return float(np.mean([
        y_true[index] in classes[top[index]]
        for index in range(len(y_true))
    ]))


def benchmark_predict(predict_fn, X: np.ndarray, repeats: int = 3) -> dict:
    """Measure per-sample model prediction latency (feature extraction excluded)."""
    if X.ndim < 2 or len(X) == 0:
        raise ValueError("X harus berisi setidaknya satu sampel")
    if repeats < 1:
        raise ValueError("repeats harus minimal 1")
    durations = []
    for _ in range(repeats):
        for sample in X:
            start = time.perf_counter()
            predict_fn(sample.reshape(1, -1))
            durations.append((time.perf_counter() - start) * 1000.0)
    ordered = sorted(durations)
    p95 = ordered[min(len(ordered) - 1, int(np.ceil(0.95 * len(ordered))) - 1)]
    return {"mean_ms": float(np.mean(durations)),
            "p95_ms": float(p95)}


def similar_sign_mistakes(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[dict]:
    pairs = Counter(
        (a.item() if hasattr(a, "item") else a,
         b.item() if hasattr(b, "item") else b)
        for a, b in zip(y_true, y_pred)
        if a != b
    )
    total = sum(pairs.values())
    return [
        {"true": true, "predicted": pred, "count": count,
         "percent": round(count / total * 100, 2) if total else 0.0}
        for (true, pred), count in pairs.most_common()
    ]


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
    classes: np.ndarray | None = None,
    k: int = 3,
    labels: list[str] | None = None,
) -> dict:
    """Metrik lengkap; Top-k dihitung bila skor probabilitas tersedia."""
    metrics = classification_metrics(y_true, y_pred, labels=labels)
    metrics["top3_accuracy"] = (
        topk_label_accuracy(scores, y_true, classes, k=k)
        if scores is not None and classes is not None else None
    )
    return metrics


def similar_pair_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pairs: tuple[tuple[str, str], ...] = SIMILAR_LETTER_PAIRS,
) -> list[dict]:
    """Jumlah kesalahan pada pasangan huruf mirip, dua arah."""
    def _label(value):
        return value.item() if hasattr(value, "item") else value

    mistakes = Counter(
        (_label(true), _label(pred))
        for true, pred in zip(y_true, y_pred)
        if true != pred
    )
    total = sum(mistakes.values())
    return [
        {
            "true": true,
            "predicted": predicted,
            "count": mistakes.get((true, predicted), 0),
            "percent": round(
                mistakes.get((true, predicted), 0) / total * 100, 2
            ) if total else 0.0,
        }
        for first, second in pairs
        for true, predicted in ((first, second), (second, first))
    ]
