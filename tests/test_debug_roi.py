"""Debug ROI webcam: artefak, PiP, segmentasi latar, dan metadata model."""
import importlib.util
import sys
import types
from pathlib import Path

import cv2
import numpy as np

from sibi_hogsvm.config import Config
from sibi_hogsvm.features import extract_hog
from sibi_hogsvm.inference.hand_detector import (
    MediaPipeHandDetector,
    plain_background,
)
from sibi_hogsvm.inference.live import LiveSignPipeline

SCRIPT = (Path(__file__).resolve().parents[1]
          / "scripts" / "webcam_tts_demo.py")
_spec = importlib.util.spec_from_file_location("webcam_tts_demo", SCRIPT)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
CFG = Config()


def test_extract_hog_visualize_returns_same_vector_plus_image():
    gray = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    vector = extract_hog(gray, CFG.hog)
    vector_viz, hog_image = extract_hog(gray, CFG.hog, visualize=True)
    assert np.array_equal(vector, vector_viz)
    assert hog_image.shape == gray.shape


def test_plain_background_keeps_foreground_and_paints_rest():
    frame = np.full((8, 8, 3), 200, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.float32)
    mask[:4] = 1.0
    out = plain_background(frame, mask, 255)
    assert out.dtype == np.uint8
    assert out[:4].min() == 200
    assert out[4:].max() == 255


def test_plain_background_ignores_missing_or_mismatched_mask():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    assert plain_background(frame, None) is frame
    assert plain_background(frame, np.ones((4, 4), np.float32)) is frame


def test_detector_segments_background_with_selfie_mask(monkeypatch):
    class _Seg:
        def __init__(self, **kwargs):
            pass

        def process(self, rgb):
            mask = np.zeros(rgb.shape[:2], dtype=np.float32)
            mask[:, : rgb.shape[1] // 2] = 1.0
            return types.SimpleNamespace(segmentation_mask=mask)

        def close(self):
            pass

    class _Hands:
        def __init__(self, **kwargs):
            pass

        def process(self, rgb):
            return types.SimpleNamespace(multi_hand_landmarks=None)

        def close(self):
            pass

    fake = types.ModuleType("mediapipe")
    fake.solutions = types.SimpleNamespace(
        hands=types.SimpleNamespace(Hands=_Hands),
        selfie_segmentation=types.SimpleNamespace(SelfieSegmentation=_Seg),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake)

    detector = MediaPipeHandDetector(background=255)
    out = detector.segment(np.full((10, 10, 3), 7, dtype=np.uint8))
    assert (out[:, :5] == 7).all()
    assert (out[:, 5:] == 255).all()
    detector.close()


class _SegmentingDetector:
    def detect(self, frame):
        return 0, 0, 8, 8

    def segment(self, frame):
        return np.full_like(frame, 255)


class _StubPredictor:
    def predict_image(self, roi, top_k=3):
        assert roi.min() == 255  # ROI yang masuk sudah berlatar polos
        return {
            "prediction": {"label": "A", "score": 1.0},
            "top_k": [{"label": "A", "score": 1.0}],
            "is_confident": True,
            "preprocessed": np.zeros((64, 64), dtype=np.uint8),
        }


def test_pipeline_feeds_segmented_roi_and_exposes_debug_images():
    pipeline = LiveSignPipeline(_StubPredictor(), _SegmentingDetector(), CFG)
    state = pipeline.process(np.zeros((16, 16, 3), dtype=np.uint8), now=0.0)
    assert state["roi"] is not None and state["roi"].max() == 0
    assert state["preprocessed"] is not None
    assert state["preprocessed"].shape == (64, 64)


def test_save_debug_artifacts_writes_three_pngs(tmp_path):
    roi = np.full((50, 50, 3), 90, dtype=np.uint8)
    preprocessed = np.full((64, 64), 128, dtype=np.uint8)
    hog_image = np.full((64, 64), 40, dtype=np.uint8)
    paths = _module.save_debug_artifacts(
        roi, preprocessed, hog_image, tmp_path
    )
    assert [path.name for path in paths] == list(_module.DEBUG_FILES)
    for path in paths:
        assert cv2.imread(str(path)) is not None
    assert _module.save_debug_artifacts(None, None, None, tmp_path / "x") == []


def test_hog_visualization_is_uint8_and_none_safe():
    preprocessed = np.random.default_rng(1).integers(
        0, 256, (64, 64), dtype=np.uint8
    )
    image = _module.hog_visualization(preprocessed, CFG)
    assert image.dtype == np.uint8
    assert image.shape == preprocessed.shape
    assert _module.hog_visualization(None, CFG) is None


def test_draw_pip_keeps_frame_shape_and_paints_corner():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = _module.draw_pip(frame, np.full((64, 64), 128, dtype=np.uint8))
    assert out.shape == frame.shape
    assert out[20, 320 - 90].any()
    assert out[200, 20].sum() == 0


def test_print_model_metadata_shows_provenance(capsys):
    class _Predictor:
        def describe(self):
            return {
                "trained_on": ["synthetic"],
                "trained_samples": 460,
                "cv_macro_f1": 0.91,
                "classes": ["A", "B"],
            }

    info = _module.print_model_metadata(_Predictor())
    out = capsys.readouterr().out
    assert info["trained_on"] == ["synthetic"]
    assert "synthetic" in out and "460" in out
    assert "0.9100" in out and "AB" in out
