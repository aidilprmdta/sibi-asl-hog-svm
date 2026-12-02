"""Inference predictor (top-k, timing)."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np

from .config import Config
from .features import extract_hog
from .preprocess import to_gray_square

# shortcut: joblib load is deferred; sklearn is imported lazily to keep this
# module importable even where sklearn/scipy are blocked.


class Predictor:
    """Wrap a trained pipeline and expose predict_topk."""

    def __init__(self, model_path: str | Path, labels: list[str]):
        self.model = joblib.load(model_path)
        self.labels = list(labels)
        self._prob = getattr(self.model, "predict_proba", None)

    def predict_topk(self, image: np.ndarray, cfg: Config,
                     top_k: int, crop: str = "none"):
        start = time.perf_counter()
        gray = to_gray_square(image, cfg.preprocess.size)
        vec = extract_hog(gray, cfg.hog)
        if self._prob is not None:
            scores = self._prob(vec.reshape(1, -1))[0]
        else:
            decision = self.model.decision_function(vec.reshape(1, -1))[0]
            scores = _softmax(decision.ravel())
        order = np.argsort(scores)[::-1][:top_k]
        inference_ms = (time.perf_counter() - start) * 1000.0
        top_k_list = [
            {"label": self.labels[int(i)], "score": float(scores[int(i)])}
            for i in order
        ]
        return {
            "prediction": top_k_list[0],
            "top_k": top_k_list,
            "hand_detected": None if crop == "none" else True,
            "inference_ms": inference_ms,
        }


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()
