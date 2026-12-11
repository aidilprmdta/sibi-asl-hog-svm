"""Demo web interaktif (Streamlit) untuk pengguna akhir sesuai User Flow v0.3."""
from __future__ import annotations

import hashlib
import os
import time

import cv2
import numpy as np
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from sibi_hogsvm.config import Config
from sibi_hogsvm.inference import (
    AsyncTTSEngine,
    FingerspellingBuffer,
    TemporalStabilizer,
)

try:  # streamlit run menjalankan berkas sebagai skrip, bukan paket
    from .client import PredictionError, predict_image
except ImportError:  # pragma: no cover - jalur `streamlit run`
    from sibi_hogsvm.demo.client import PredictionError, predict_image

CFG = Config()
THRESHOLD = CFG.serve.confidence_threshold
MODE_LETTER = "Huruf Langsung"
MODE_WORD = "Rangkai Kata"
FRIENDLY_ERRORS = {
    "CONNECTION_ERROR": "Layanan prediksi tidak terhubung",
    "REQUEST_TIMEOUT": "Layanan prediksi tidak merespons. Coba lagi.",
    "REQUEST_ERROR": "Permintaan ke layanan gagal. Coba lagi.",
    "MODEL_NOT_LOADED": "Sistem sedang menyiapkan model, mohon tunggu sebentar...",
    "IMAGE_TOO_LARGE": "Ukuran gambar maksimal 5 MB.",
    "UNSUPPORTED_MEDIA_TYPE":
        "Format berkas tidak didukung. Gunakan gambar JPG atau PNG.",
    "INVALID_IMAGE": "Format berkas tidak didukung. Gunakan gambar JPG atau PNG.",
}
LOW_CONFIDENCE_HINT = (
    "Belum yakin — dekatkan tangan ke kotak & gunakan latar polos"
)


class _NullTts:
    """Stub tanpa perangkat audio (juga dipakai saat tes)."""

    available = False

    def speak(self, text, mode="sentence", rate=None) -> bool:
        return False

    def close(self) -> None:
        pass


class _RecordingTts(_NullTts):
    available = True

    def __init__(self) -> None:
        self.spoken: list[tuple] = []

    def speak(self, text, mode="sentence", rate=None) -> bool:
        self.spoken.append((text, mode, rate))
        return True


def _make_tts():
    choice = os.environ.get("SIBI_DEMO_TTS", "").lower()
    if choice == "disabled":
        return _NullTts()
    if choice == "recording":
        return _RecordingTts()
    return AsyncTTSEngine(rate=CFG.serve.tts_rate)


def roi_box(width: int, height: int, ratio: float = 0.7) -> tuple[int, int, int, int]:
    side = int(min(width, height) * ratio)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return x1, y1, x1 + side, y1 + side


def annotate_roi(frame: np.ndarray, ratio: float = 0.7) -> np.ndarray:
    annotated = frame.copy()
    x1, y1, x2, y2 = roi_box(frame.shape[1], frame.shape[0], ratio)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(annotated, "ROI", (x1 + 6, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    return annotated


def crop_roi(frame: np.ndarray, ratio: float = 0.7) -> np.ndarray:
    x1, y1, x2, y2 = roi_box(frame.shape[1], frame.shape[0], ratio)
    return frame[y1:y2, x1:x2]


def hand_fills_roi(roi: np.ndarray, min_fraction: float = 0.06) -> bool:
    """Perkiraan kasar: tangan harus mengisi sebagian ROI (Otsu)."""
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.count_nonzero(mask)) / mask.size >= min_fraction


def confidence_hint(score: float, threshold: float = THRESHOLD) -> str | None:
    return LOW_CONFIDENCE_HINT if score < threshold else None


def friendly_error(code: str, fallback: str) -> str:
    return FRIENDLY_ERRORS.get(code, fallback)


def handle_lock(mode: str, label: str, buffer: FingerspellingBuffer,
                speak) -> str | None:
    """Mode 1 langsung ucapkan huruf; Mode 2 tambahkan ke buffer teks."""
    if mode == MODE_LETTER:
        speak(label, "char")
        return label
    buffer.append_char(label)
    return None


def speak(tts, muted: bool, text: str, mode: str = "sentence") -> bool:
    if muted or not text or not getattr(tts, "available", False):
        return False
    return tts.speak(text, mode=mode, rate=CFG.serve.tts_rate)


def _api_base() -> str:
    try:
        return st.secrets.get("API_BASE", "http://localhost:8000")
    except StreamlitSecretNotFoundError:
        return "http://localhost:8000"


def _state(key: str, factory):
    if key not in st.session_state:
        st.session_state[key] = factory()
    return st.session_state[key]


def _predict_roi(data: bytes):
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                         cv2.IMREAD_COLOR)
    if frame is None:
        return None, PredictionError(
            400, "INVALID_IMAGE",
            FRIENDLY_ERRORS["INVALID_IMAGE"],
        )
    ok, encoded = cv2.imencode(".jpg", crop_roi(frame))
    if not ok:
        return None, PredictionError(
            400, "INVALID_IMAGE", FRIENDLY_ERRORS["INVALID_IMAGE"]
        )
    return predict_image(_api_base(), encoded.tobytes(), "roi.jpg",
                         top_k=3, crop="none")


def _process_frame(data: bytes, mode: str, muted: bool, tts,
                   stabilizer: TemporalStabilizer,
                   buffer: FingerspellingBuffer) -> dict:
    result, error = _predict_roi(data)
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                         cv2.IMREAD_COLOR)
    if error is not None or result is None:
        return {"result": None, "error": error, "frame": frame, "status": None}
    best = result["top_k"][0]
    confident = best["score"] >= THRESHOLD
    status = stabilizer.update(best["label"], confident,
                               now=time.monotonic())
    if status["locked"]:
        handle_lock(mode, best["label"], buffer,
                    lambda text, kind: speak(tts, muted, text, kind))
    return {"result": result, "error": None, "frame": frame, "status": status}


def _render_result(state: dict) -> None:
    error = state["error"]
    if error is not None:
        st.error(friendly_error(error.code, error.message))
        if st.button("Coba Lagi", key="retry_prediction"):
            if "last_digest" in st.session_state:
                del st.session_state["last_digest"]
            st.rerun()
        return

    result = state["result"]
    status = state["status"]
    top = result["top_k"]
    best = top[0]
    confidence = float(status["progress"]) if status else 0.0
    st.progress(
        min(confidence, 1.0),
        text=(f"Tahan gestur {confidence * 100:.0f}% dari "
              f"{CFG.serve.dwell_time_sec:.1f} detik"),
    )
    st.subheader(f":blue[Prediksi: {best['label']}]")
    for candidate in top:
        st.progress(float(candidate["score"]),
                    text=f"{candidate['label']} · {candidate['score']:.0%}")

    hint = confidence_hint(best["score"])
    if hint:
        st.warning(hint)
    frame = state["frame"]
    if frame is not None and not hand_fills_roi(crop_roi(frame)):
        st.caption("Posisikan tangan memenuhi kotak pandu.")


def main() -> None:
    st.set_page_config(page_title="Pengenalan huruf isyarat",
                       page_icon=":material/sign_language:")
    st.title("Pengenalan Huruf Isyarat")
    st.caption("SIBI/ASL · HOG-SVM")
    st.info(
        "Posisikan satu tangan di dalam kotak ROI, jarak cukup dekat, "
        "pencahayaan merata, dan latar polos bila memungkinkan. Huruf "
        "**J** dan **Z** belum didukung (isyarat bergerak)."
    )

    mode = st.radio("Mode interaksi", [MODE_LETTER, MODE_WORD],
                    horizontal=True)
    muted = st.toggle("Mute audio", value=False)
    tts = _state("tts", _make_tts)
    if not getattr(tts, "available", False) or muted:
        st.caption("Audio nonaktif — hasil tetap tampil sebagai teks.")

    camera_disabled = os.environ.get("SIBI_DEMO_DISABLE_CAMERA") == "1"
    camera = None
    if camera_disabled:
        st.warning(
            "Kamera tidak dapat diakses. Gunakan panel Unggah Gambar di "
            "bawah sebagai mode cadangan."
        )
    else:
        camera = st.camera_input("Ambil gambar dari kamera")

    uploaded = st.file_uploader("Unggah gambar (JPG/PNG)",
                                type=["jpg", "jpeg", "png"])

    buffer = _state("buffer", FingerspellingBuffer)
    stabilizer = _state(
        "stabilizer",
        lambda: TemporalStabilizer(
            buffer_size=CFG.serve.buffer_size,
            dwell_time_sec=CFG.serve.dwell_time_sec,
            cooldown_sec=CFG.serve.dwell_time_sec,
        ),
    )

    source = camera if camera is not None else uploaded
    frame_state = None
    if source is not None:
        data = source.getvalue()
        digest = hashlib.sha1(data).hexdigest()
        if st.session_state.get("last_digest") != digest:
            st.session_state["last_digest"] = digest
            st.session_state["last_state"] = _process_frame(
                data, mode, muted, tts, stabilizer, buffer
            )
        frame_state = st.session_state.get("last_state")
        preview = frame_state.get("frame") if frame_state else None
        if preview is not None:
            st.image(
                cv2.cvtColor(annotate_roi(preview), cv2.COLOR_BGR2RGB),
                channels="RGB",
                caption="Pratinjau dengan kotak ROI di tengah",
            )
        if frame_state is not None:
            _render_result(frame_state)

    st.divider()
    st.subheader("Rangkai kata")
    columns = st.columns(4)
    if columns[0].button("SPACE — spasi & ucapkan", key="action_space"):
        speak(tts, muted, buffer.add_space(), "word")
    if columns[1].button("BACKSPACE — hapus huruf", key="action_backspace"):
        buffer.backspace()
    if columns[2].button("C — bersihkan", key="action_clear"):
        buffer.clear()
    if columns[3].button("ENTER — baca kalimat", key="action_speak"):
        speak(tts, muted, buffer.text(), "sentence")
    st.text_input("Teks kalimat", value=buffer.text(), disabled=True)
    st.caption("Shortcut desktop (versi OpenCV): SPACE / BACKSPACE / C / ENTER.")


if __name__ == "__main__":
    main()
