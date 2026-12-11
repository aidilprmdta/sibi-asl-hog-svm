"""Demo webcam OpenCV lokal: ROI, dwell progress, dan TTS asinkron.

Kontrol: q keluar · m mute · 1/2 mode · SPASI spasi & ucapkan ·
BACKSPACE hapus huruf · c bersihkan · ENTER baca kalimat.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sibi_hogsvm.config import Config
from sibi_hogsvm.inference import (
    AsyncTTSEngine,
    FingerspellingBuffer,
    SignLanguagePredictor,
    TemporalStabilizer,
)

FONT = cv2.FONT_HERSHEY_SIMPLEX
MODE_LETTER = "Huruf Langsung"
MODE_WORD = "Rangkai Kata"
KEYS = "q keluar | m mute | 1/2 mode | SPASI | BACKSPACE | c | ENTER"


def roi_box(width: int, height: int, ratio: float = 0.7):
    """Kotak ROI persegi di tengah frame: (x1, y1, x2, y2)."""
    side = int(min(width, height) * ratio)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return x1, y1, x1 + side, y1 + side


def progress_width(x1: int, x2: int, progress: float) -> int:
    """Lebar bar dwell yang terisi (0..x2-x1)."""
    clamped = min(max(float(progress), 0.0), 1.0)
    return int((x2 - x1) * clamped)


def draw_overlay(frame: np.ndarray, box, top: list[tuple[str, float]],
                 progress: float, mode: str, muted: bool, text: str,
                 fps: float) -> np.ndarray:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    filled = progress_width(x1, x2, progress)
    cv2.rectangle(frame, (x1, y2 - 8), (x1 + filled, y2), (0, 255, 0), -1)
    cv2.putText(frame, f"Tahan gestur {progress * 100:.0f}%",
                (x1, y1 - 10), FONT, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    if top:
        cv2.putText(frame, top[0][0], (x2 + 20, y1 + 60), FONT, 2.0,
                    (0, 255, 0), 4, cv2.LINE_AA)
        for rank, (label, score) in enumerate(top):
            cv2.putText(frame, f"{rank + 1}. {label} {score * 100:.0f}%",
                        (10, 30 + rank * 28), FONT, 0.7,
                        (0, 255, 0) if rank == 0 else (255, 255, 255), 2,
                        cv2.LINE_AA)
    audio = "Audio nonaktif" if muted else "Audio aktif"
    cv2.putText(frame, f"Mode: {mode} | {audio}", (10, 120), FONT, 0.6,
                (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Kata: {text}", (10, 150), FONT, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "J dan Z belum didukung", (10, 178), FONT, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    height, width = frame.shape[:2]
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, height - 12), FONT, 0.55,
                (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, KEYS, (max(0, width - 520), height - 12), FONT, 0.45,
                (200, 200, 200), 1, cv2.LINE_AA)
    return frame


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",
                        default="artifacts/models/hogsvm-sibi-64-v1")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--roi-ratio", type=float, default=0.7)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = Config.from_yaml(args.config)
    model_path = Path(args.model_dir) / "model.joblib"
    if not model_path.is_file():
        print(f"Model tidak ditemukan: {model_path}")
        return 2
    predictor = SignLanguagePredictor(model_path, cfg.labels)
    tts = AsyncTTSEngine(rate=cfg.serve.tts_rate)
    stabilizer = TemporalStabilizer(
        buffer_size=cfg.serve.buffer_size,
        dwell_time_sec=cfg.serve.dwell_time_sec,
        cooldown_sec=cfg.serve.dwell_time_sec,
    )
    buffer = FingerspellingBuffer()
    muted = False
    mode = MODE_WORD

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print("Kamera tidak dapat diakses. Gunakan mode Unggah Gambar di demo "
              "Streamlit.")
        return 2

    stamps: deque[float] = deque(maxlen=30)
    progress = 0.0
    top: list[tuple[str, float]] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Frame kamera tidak dapat dibaca; keluar.")
                return 2
            height, width = frame.shape[:2]
            box = roi_box(width, height, args.roi_ratio)
            x1, y1, x2, y2 = box
            result = predictor.predict_image(frame[y1:y2, x1:x2], top_k=3)
            top = [(c["label"], c["score"]) for c in result["top_k"]]
            status = stabilizer.update(result["prediction"]["label"],
                                       result["is_confident"])
            progress = status["progress"]
            if status["locked"]:
                letter = status["letter"]
                if mode == MODE_LETTER:
                    if not muted:
                        tts.speak(letter, "char", cfg.serve.tts_rate)
                else:
                    buffer.append_char(letter)
                    progress = 0.0

            stamps.append(time.perf_counter())
            fps = ((len(stamps) - 1) / (stamps[-1] - stamps[0])
                   if len(stamps) > 1 and stamps[-1] > stamps[0] else 0.0)
            draw_overlay(frame, box, top, progress, mode, muted,
                         buffer.text(), fps)
            cv2.imshow("SIBI/ASL HOG-SVM · Demo Teks & Suara", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return 0
            if key == ord("m"):
                muted = not muted
            elif key == ord("1"):
                mode = MODE_LETTER
            elif key == ord("2"):
                mode = MODE_WORD
            elif key == ord(" "):
                word = buffer.add_space()
                if word and not muted:
                    tts.speak(word, "word", cfg.serve.tts_rate)
            elif key == 8:
                buffer.backspace()
            elif key == ord("c"):
                buffer.clear()
            elif key == 13 and not muted:
                tts.speak(buffer.text(), "sentence", cfg.serve.tts_rate)
    finally:
        capture.release()
        cv2.destroyAllWindows()
        tts.close()


if __name__ == "__main__":
    raise SystemExit(main())
