"""Skenario U-01..U-07 untuk demo Streamlit sesuai User Flow v0.3."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

APP_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "sibi_hogsvm" / "demo" / "app.py"
)


def _app_module():
    spec = importlib.util.spec_from_file_location(
        "sibi_demo_app_under_test", APP_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _png_bytes() -> bytes:
    ok, buffer = cv2.imencode(".png",
                              np.full((96, 96, 3), 200, dtype=np.uint8))
    assert ok
    return buffer.tobytes()


def _run(monkeypatch, tts: str = "recording") -> AppTest:
    monkeypatch.setenv("SIBI_DEMO_DISABLE_CAMERA", "1")
    monkeypatch.setenv("SIBI_DEMO_TTS", tts)
    return AppTest.from_file(str(APP_PATH)).run()


def _prediction(score: float = 0.9) -> dict:
    others = [(0.6 - score / 2, "B"), (0.4 - score / 2, "C")]
    top = [{"label": "A", "score": score}]
    top += [
        {"label": label, "score": value if value > 0 else 0.01}
        for value, label in others
    ]
    return {
        "request_id": "test",
        "model_id": "hogsvm-sibi-64-v1",
        "prediction": top[0],
        "top_k": top,
        "hand_detected": None,
        "inference_ms": 1.5,
    }


def test_u01_camera_denied_shows_fallback_upload(monkeypatch):
    app = _run(monkeypatch)
    assert not app.exception
    warnings = " ".join(item.value for item in app.warning)
    assert "Kamera tidak dapat diakses" in warnings
    assert len(app.file_uploader) == 1


def test_u02_invalid_file_message(monkeypatch):
    app = _run(monkeypatch)
    app.file_uploader[0].upload("rusak.png", b"bukan gambar").run()
    assert not app.exception
    assert app.error[0].value == (
        "Format berkas tidak didukung. Gunakan gambar JPG atau PNG."
    )


def test_u03_too_large_message(monkeypatch):
    from sibi_hogsvm.demo.client import PredictionError

    error = PredictionError(413, "IMAGE_TOO_LARGE", "terlalu besar")
    with patch("sibi_hogsvm.demo.client.predict_image",
               return_value=(None, error)):
        app = _run(monkeypatch)
        app.file_uploader[0].upload("besar.png", _png_bytes()).run()
    assert not app.exception
    assert app.error[0].value == "Ukuran gambar maksimal 5 MB."


def test_u04_low_confidence_holds_timer(monkeypatch):
    low = _prediction(score=0.5)
    with patch("sibi_hogsvm.demo.client.predict_image",
               return_value=(low, None)):
        app = _run(monkeypatch)
        app.file_uploader[0].upload("tangan.png", _png_bytes()).run()
    assert not app.exception
    assert app.warning[-1].value == (
        "Belum yakin — dekatkan tangan ke kotak & gunakan latar polos"
    )


def test_u05_audio_unavailable_keeps_visual(monkeypatch):
    app = _run(monkeypatch, tts="disabled")
    assert not app.exception
    captions = " ".join(item.value for item in app.caption)
    assert "Audio nonaktif — hasil tetap tampil sebagai teks." in captions


def test_u06_api_down_shows_retry(monkeypatch):
    from sibi_hogsvm.demo.client import PredictionError

    error = PredictionError(0, "CONNECTION_ERROR", "Layanan tidak dapat "
                                                "dijangkau.")
    with patch("sibi_hogsvm.demo.client.predict_image",
               return_value=(None, error)):
        app = _run(monkeypatch)
        app.file_uploader[0].upload("tangan.png", _png_bytes()).run()
    assert not app.exception
    assert app.error[0].value == "Layanan prediksi tidak terhubung"
    assert any(button.label.startswith("Coba Lagi") for button in app.button)


def test_u07_dynamic_letters_note_is_always_visible(monkeypatch):
    app = _run(monkeypatch)
    assert not app.exception
    info = " ".join(item.value for item in app.info)
    assert "J" in info and "Z" in info
    assert "belum didukung" in info


def test_u07_mode_buttons_and_lock_actions(monkeypatch):
    module = _app_module()
    from sibi_hogsvm.inference import FingerspellingBuffer

    recording = module._RecordingTts()
    letter_offset = module.MODE_LETTER
    buffer = FingerspellingBuffer()
    assert module.handle_lock(letter_offset, "A", buffer,
                              lambda text, kind: recording.speak(
                                  text, kind)) == "A"
    assert recording.spoken == [("A", "char", None)]
    assert module.handle_lock(module.MODE_WORD, "B", buffer,
                              lambda *args: None) is None
    assert buffer.text() == "B"

    app = _run(monkeypatch)
    labels = [button.label for button in app.button]
    assert any("SPACE" in label for label in labels)
    assert any("BACKSPACE" in label for label in labels)
    assert any(label.startswith("C ") or "bersihkan" in label
               for label in labels)
    assert any("ENTER" in label for label in labels)
    app.button[1].click().run()
    assert not app.exception
