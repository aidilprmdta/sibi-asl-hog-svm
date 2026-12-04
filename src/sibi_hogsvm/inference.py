"""Inference predictor (top-k, timing)."""
from __future__ import annotations

import time
import json
from pathlib import Path

import joblib
import numpy as np

from .config import Config
from .features import extract_hog
from .preprocess import auto_crop_hand, to_gray_square

# shortcut: joblib load is deferred; sklearn is imported lazily to keep this
# module importable even where sklearn/scipy are blocked.


class Predictor:
    """Wrap a trained pipeline and expose predict_topk."""

    def __init__(self, model_path: str | Path, labels: list[str]):
        self.model = joblib.load(model_path)
        self.labels = list(labels)
        self._prob = getattr(self.model, "predict_proba", None)
        svc = getattr(self.model, "named_steps", {}).get("svc")
        self.svm_params = {
            "C": getattr(svc, "C", None),
            "gamma": getattr(svc, "gamma", None),
            "kernel": getattr(svc, "kernel", None),
        }
        self.model_classes = getattr(self.model, "classes_", None)
        if self.model_classes is None:
            self.model_classes = getattr(svc, "classes_", None)
        metrics_path = Path(model_path).with_name("metrics.json")
        self.metrics = {}
        if metrics_path.is_file():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    def predict_topk(self, image: np.ndarray, cfg: Config,
                     top_k: int, crop: str = "none"):
        start = time.perf_counter()
        hand_detected: bool | None = None
        work_image = image
        if crop == "auto":
            work_image, hand_detected = auto_crop_hand(image)
        gray = to_gray_square(work_image, cfg.preprocess.size)
        vec = extract_hog(gray, cfg.hog)
        if self._prob is not None:
            scores = self._prob(vec.reshape(1, -1))[0]
        else:
            decision = self.model.decision_function(vec.reshape(1, -1))[0]
            scores = _softmax(decision.ravel())
        order = np.argsort(scores)[::-1][:top_k]
        inference_ms = (time.perf_counter() - start) * 1000.0
        classes = self.model_classes
        top_k_list = [
            {"label": str(classes[int(i)] if classes is not None
                          else self.labels[int(i)]),
             "score": float(scores[int(i)])}
            for i in order
        ]
        return {
            "prediction": top_k_list[0],
            "top_k": top_k_list,
            "hand_detected": hand_detected,
            "inference_ms": inference_ms,
        }


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()
