"""Tes fungsi demo webcam (tanpa kamera/GUI)."""
import importlib.util
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pytest

SCRIPT_PATH = (Path(__file__).resolve().parents[1]
               / "scripts" / "webcam_demo.py")
_spec = importlib.util.spec_from_file_location("webcam_demo", SCRIPT_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


class StubModel:
    classes_ = np.array(["A", "B", "C"])

    def predict_proba(self, X):
        return np.array([[0.6, 0.3, 0.1]])


def test_roi_bounds_centered():
    assert _mod.roi_bounds(640, 480, 300) == (170, 90, 470, 390)


def test_roi_bounds_clamped_when_frame_smaller():
    assert _mod.roi_bounds(200, 200, 300) == (0, 0, 200, 200)


def test_process_roi_returns_sorted_top3():
    config = {"preprocessing": {"img_size": [128, 128],
                                "normalization": "minmax"},
              "hog": {"orientations": 9, "pixels_per_cell": [8, 8],
                      "cells_per_block": [2, 2], "block_norm": "L2-Hys"}}
    roi = np.random.default_rng(0).integers(0, 256, (300, 300, 3),
                                            dtype=np.uint8)
    top3, elapsed_ms = _mod.process_roi(roi, StubModel(),
                                        list(StubModel.classes_), config)
    assert [label for label, _ in top3] == ["A", "B", "C"]
    scores = [score for _, score in top3]
    assert scores == sorted(scores, reverse=True)
    assert sum(scores) <= 1.0 + 1e-9
    assert elapsed_ms >= 0.0


def test_draw_overlay_keeps_frame_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    top3 = [("A", 0.6), ("B", 0.3), ("C", 0.1)]
    out = _mod.draw_overlay(frame, (170, 90, 470, 390), top3, 12.5, 8.3)
    assert out.shape == frame.shape


def test_load_model_reads_joblib_payload(tmp_path):
    model_path = tmp_path / "model.joblib"
    joblib.dump({"model": StubModel(), "best_params": {"svc__C": 1},
                 "cv_score": 0.9}, model_path)
    model, classes = _mod.load_model(model_path)
    assert isinstance(model, StubModel)
    assert classes == ["A", "B", "C"]


class NoProba:
    """Model tanpa predict_proba, untuk tes penolakan di load_model."""
    classes_ = np.array(["A", "B", "C"])


def test_load_model_rejects_model_without_proba(tmp_path):
    model_path = tmp_path / "bad.joblib"
    joblib.dump({"model": NoProba()}, model_path)
    with pytest.raises(SystemExit, match="predict_proba"):
        _mod.load_model(model_path)


def test_main_exits_cleanly_when_camera_missing(tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    joblib.dump({"model": StubModel(), "best_params": {},
                 "cv_score": 0.9}, model_path)

    class FakeCapture:
        def is_opened(self):
            return False

    monkeypatch.setattr(_mod.cv2, "VideoCapture", lambda index: FakeCapture())
    monkeypatch.setattr(sys, "argv", [
        "webcam_demo.py", "--model", str(model_path), "--camera", "99"])
    with pytest.raises(SystemExit, match="Kamera"):
        _mod.main()
