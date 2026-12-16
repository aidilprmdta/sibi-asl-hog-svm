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
    landmarks_to_square_box,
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


def test_plain_background_disabled_when_value_is_none():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.float32)
    assert plain_background(frame, mask, None) is frame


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


def test_image_stats_and_format_match_dataset_comparison():
    image = np.full((64, 64), 7, dtype=np.uint8)
    stats = _module.image_stats(image)
    assert stats["shape"] == (64, 64) and stats["dtype"] == np.uint8
    assert stats["min"] == stats["max"] == 7
    text = _module.format_stats(stats)
    assert "shape=(64, 64)" in text and "mean=7.00" in text


def test_clean_modes_map_to_background_values():
    assert _module.CLEAN_MODES[0] == "none"
    assert _module.CLEAN_BACKGROUND["none"] is None
    assert _module.CLEAN_BACKGROUND["skin_hsv"] == 0
    assert _module.CLEAN_BACKGROUND["mediapipe_mask"] == 255


def test_draw_jitter_box_draws_thin_edge_and_ignores_none():
    frame = np.zeros((60, 60, 3), dtype=np.uint8)
    assert _module.draw_jitter_box(frame, None) is frame
    out = _module.draw_jitter_box(frame, (10, 10, 50, 50))
    assert out[10, 30].any() and not out[12, 30].any()  # tepi 1px saja


def test_diagnose_sync_reads_manifest_labels():
    """Diagnosa membaca 5 label dari manifest dan menyimpan praproses sampel C."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "diagnose_sync.py"
    spec = importlib.util.spec_from_file_location("diagnose_sync", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.LABELS == ("A", "B", "C", "L", "O")
    assert module.DUMP_FILE == "dataset_sample_C.png"
    manifest = Path("manifests/manifest_sibi.csv")
    if not manifest.is_file():
        return
    grouped = module.manifest_paths(manifest)
    assert set(grouped) == set(module.LABELS)
    assert all(grouped[label] for label in module.LABELS)


def test_square_box_is_one_to_one_with_padding():
    """Kotak ROI webcam harus persegi 1:1 dengan padding 20% terpotong frame."""
    class _P:
        def __init__(self, x, y):
            self.x, self.y = x, y

    # Tangan 100x40 px di frame 640x480: bbox non-persegi.
    corners = [_P(0.40, 0.40), _P(0.50, 0.40), _P(0.40, 0.45), _P(0.50, 0.45)]
    x1, y1, x2, y2 = landmarks_to_square_box(corners, 640, 480, 0.20)
    assert (x2 - x1) == (y2 - y1)  # persegi 1:1
    side = 0.10 * 640 * 1.4
    assert abs((x2 - x1) - side) <= 2
    assert x1 >= 0 and y1 >= 0 and x2 <= 640 and y2 <= 480


def test_square_box_falls_back_when_clamped_empty():
    class _P:
        def __init__(self, x, y):
            self.x, self.y = x, y

    # Semua landmark di satu titik: kotak degenerasi -> fallback bbox biasa.
    points = [_P(0.5, 0.5) for _ in range(21)]
    box = landmarks_to_square_box(points, 100, 100, 0.20)
    assert box[2] > box[0] and box[3] > box[1]


def test_live_pipeline_prefers_square_detector():
    class _Detector:
        square_called = False

        def detect(self, frame):
            return 1, 1, 5, 5

        def detect_square(self, frame):
            self.square_called = True
            return 0, 0, 8, 8

    class _Predictor:
        def predict_image(self, roi, top_k=3):
            return {"prediction": {"label": "A", "score": 1.0},
                    "top_k": [{"label": "A", "score": 1.0}],
                    "is_confident": True,
                    "preprocessed": np.zeros((64, 64), dtype=np.uint8)}

    detector = _Detector()
    pipeline = LiveSignPipeline(_Predictor(), detector, CFG)
    pipeline.process(np.zeros((16, 16, 3), dtype=np.uint8), now=0.0)
    assert detector.square_called is True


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
