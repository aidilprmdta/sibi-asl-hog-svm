"""Pipeline demo live: auto-crop tangan, stabilisasi, dan TTS otomatis."""
import sys
import types

import numpy as np
import pytest

from sibi_hogsvm.config import Config
from sibi_hogsvm.inference.hand_detector import (
    MediaPipeHandDetector,
    landmarks_to_box,
)
from sibi_hogsvm.inference.live import (
    MODE_LETTER,
    MODE_WORD,
    WAITING_MESSAGE,
    LiveSignPipeline,
)


class _Point:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


class _Detector:
    def __init__(self, box) -> None:
        self.box = box
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return self.box


class _Predictor:
    def __init__(self, label: str = "A", score: float = 0.95) -> None:
        self.label = label
        self.score = score
        self.calls = 0

    def predict_image(self, roi, top_k: int = 3) -> dict:
        self.calls += 1
        top = [{"label": self.label, "score": self.score},
               {"label": "B", "score": 0.03},
               {"label": "C", "score": 0.02}][:top_k]
        return {"prediction": top[0], "top_k": top,
                "is_confident": self.score >= 0.5,
                "hand_detected": True, "inference_ms": 0.0}


class _Tts:
    available = True

    def __init__(self) -> None:
        self.spoken: list[tuple] = []

    def speak(self, text, mode="sentence", rate=None) -> bool:
        self.spoken.append((text, mode))
        return True


def test_landmarks_to_box_adds_20_percent_padding():
    points = [_Point(0.4, 0.4), _Point(0.6, 0.4),
              _Point(0.4, 0.6), _Point(0.6, 0.6)]
    assert landmarks_to_box(points, 200, 100) == (72, 36, 128, 64)


def test_landmarks_to_box_clamps_to_frame():
    points = [_Point(0.0, 0.0), _Point(1.0, 1.0)]
    assert landmarks_to_box(points, 200, 100) == (0, 0, 200, 100)


def test_detector_wraps_mediapipe_hands(monkeypatch):
    class _Hands:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.closed = False

        def process(self, rgb):
            landmarks = [_Point(0.4, 0.4), _Point(0.6, 0.4),
                         _Point(0.4, 0.6), _Point(0.6, 0.6)]
            hand = types.SimpleNamespace(landmark=landmarks)
            return types.SimpleNamespace(multi_hand_landmarks=[hand])

        def close(self) -> None:
            self.closed = True

    fake = types.ModuleType("mediapipe")
    fake.solutions = types.SimpleNamespace(
        hands=types.SimpleNamespace(Hands=_Hands)
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake)

    detector = MediaPipeHandDetector()
    box = detector.detect(np.zeros((100, 200, 3), dtype=np.uint8))
    assert box == (72, 36, 128, 64)
    detector.close()
    assert detector._hands.closed is True


def test_detector_explains_missing_mediapipe(monkeypatch):
    monkeypatch.setitem(sys.modules, "mediapipe", None)
    with pytest.raises(RuntimeError, match=r"\.\[live\]"):
        MediaPipeHandDetector()



def test_no_hand_resets_timer_and_skips_svm():
    predictor = _Predictor()
    box_detector = _Detector(None)
    pipeline = LiveSignPipeline(predictor, box_detector, Config())

    state = pipeline.process(np.zeros((48, 64, 3), dtype=np.uint8), now=0.0)
    state = pipeline.process(np.zeros((48, 64, 3), dtype=np.uint8), now=0.4)

    assert state["box"] is None
    assert state["message"] == WAITING_MESSAGE
    assert state["status"]["progress"] == 0.0
    assert predictor.calls == 0
    assert box_detector.calls == 2


def test_hand_is_cropped_predicted_and_locked_with_speech():
    predictor = _Predictor()
    tts = _Tts()
    pipeline = LiveSignPipeline(predictor, _Detector((2, 2, 20, 20)),
                                Config(), tts=tts)
    frame = np.full((48, 64, 3), 180, dtype=np.uint8)

    assert pipeline.process(frame, now=0.0)["locked"] is None
    state = pipeline.process(frame, now=1.2)

    assert predictor.calls == 2
    assert state["box"] == (2, 2, 20, 20)
    assert state["locked"] == "A"
    assert state["top"][0] == ("A", 0.95)
    assert pipeline.buffer.text() == "A"
    assert tts.spoken == [("A", "char")]


def test_letter_mode_speaks_without_touching_buffer():
    tts = _Tts()
    pipeline = LiveSignPipeline(_Predictor(), _Detector((0, 0, 12, 12)),
                                Config(), tts=tts, mode=MODE_LETTER)
    frame = np.full((32, 32, 3), 90, dtype=np.uint8)

    pipeline.process(frame, now=0.0)
    pipeline.process(frame, now=1.2)

    assert pipeline.buffer.text() == ""
    assert tts.spoken == [("A", "char")]


def test_muted_and_missing_tts_do_not_fail():
    pipeline = LiveSignPipeline(_Predictor(), _Detector((0, 0, 12, 12)),
                                Config(), tts=None, mode=MODE_WORD)
    frame = np.full((32, 32, 3), 90, dtype=np.uint8)
    pipeline.muted = True
    pipeline.process(frame, now=0.0)
    pipeline.process(frame, now=1.2)
    assert pipeline.speak("HALO") is False
