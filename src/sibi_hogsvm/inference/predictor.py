"""Prediksi satu citra dari artefak model.joblib + config.json."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np

from ..config import Config
from ..features import extract_hog
from ..preprocess import auto_crop_hand, preprocess_image


class SignLanguagePredictor:
    """Muat model sekali, lalu klasifikasi citra BGR dengan Top-K + confidence."""

    def __init__(self, model_path: str | Path, labels: list[str] | None = None,
                 config_path: str | Path | None = None):
        self.model_path = Path(model_path)
        self.model = joblib.load(self.model_path)
        self.config = self._load_config(config_path)
        self.labels = list(labels) if labels is not None else self.config.labels
        self.confidence_threshold = float(
            self.config.serve.confidence_threshold
        )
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
        metrics_path = self.model_path.with_name("metrics.json")
        self.metrics = {}
        if metrics_path.is_file():
            self.metrics = json.loads(
                metrics_path.read_text(encoding="utf-8")
            )

    def _load_config(self, config_path) -> Config:
        path = (Path(config_path) if config_path is not None
                else self.model_path.with_name("config.json"))
        if not path.is_file():
            return Config()
        payload = json.loads(path.read_text(encoding="utf-8"))
        return Config.model_validate(payload.get("config", payload))

    def _scores(self, vec: np.ndarray) -> np.ndarray:
        sample = vec.reshape(1, -1)
        if self._prob is not None:
            return self._prob(sample)[0]
        decision = self.model.decision_function(sample)[0]
        exponent = np.exp(decision - decision.max())
        return exponent / exponent.sum()

    def _top_k(self, vec: np.ndarray, top_k: int) -> list[dict]:
        scores = self._scores(vec)
        order = np.argsort(scores)[::-1][:top_k]
        classes = self.model_classes
        return [
            {
                "label": str(
                    classes[int(index)] if classes is not None
                    else self.labels[int(index)]
                ),
                "score": float(scores[int(index)]),
            }
            for index in order
        ]

    def predict_image(self, bgr_img: np.ndarray, top_k: int = 3) -> dict:
        """Praproses -> HOG -> predict_proba, urut menurun + is_confident.

        ``preprocessed`` ikut dikembalikan supaya demo bisa menampilkan input
        HOG persis (PiP/debug) tanpa menghitung ulang praproses.
        """
        start = time.perf_counter()
        gray = preprocess_image(bgr_img, self.config.preprocess)
        vector = extract_hog(gray, self.config.hog)
        top = self._top_k(vector, top_k)
        return {
            "prediction": top[0],
            "top_k": top,
            "is_confident": bool(
                top[0]["score"] >= self.confidence_threshold
            ),
            "preprocessed": gray,
            "inference_ms": (time.perf_counter() - start) * 1000.0,
            "hand_detected": None,
        }

    def describe(self) -> dict:
        """Metadata artefak untuk dicetak saat demo dijalankan."""
        metrics = self.metrics if isinstance(self.metrics, dict) else {}
        random_split = metrics.get("random_split") or {}
        return {
            "trained_on": list(self.config.serve.trained_on),
            "trained_samples": metrics.get("trained_samples"),
            "cv_macro_f1": random_split.get("random_split_cv_macro_f1"),
            "classes": [str(label) for label in
                        (self.model_classes if self.model_classes is not None
                         else self.labels)],
        }

    def predict_topk(self, image: np.ndarray, cfg: Config, top_k: int,
                     crop: str = "none") -> dict:
        """Kompatibel dengan API lama (`crop="auto"` memakai HSV crop)."""
        hand_detected = None
        work_image = image
        if crop == "auto":
            work_image, hand_detected = auto_crop_hand(image)
        start = time.perf_counter()
        gray = preprocess_image(work_image, cfg.preprocess)
        top = self._top_k(extract_hog(gray, cfg.hog), top_k)
        return {
            "prediction": top[0],
            "top_k": top,
            "hand_detected": hand_detected,
            "inference_ms": (time.perf_counter() - start) * 1000.0,
        }
