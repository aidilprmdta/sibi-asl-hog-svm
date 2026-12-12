"""Demo webcam live: MediaPipe Hands + HOG-SVM + TTS otomatis.

Tangan dideteksi otomatis di mana saja di frame (tanpa ROI statis). Huruf
terkunci setelah gestur ditahan ~1.2 detik, masuk ke teks, dan langsung
diucapkan. Kontrol: q keluar, m mute, 1/2 mode, SPASI spasi, BACKSPACE hapus,
c bersihkan, ENTER baca kalimat.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sibi_hogsvm.config import Config
from sibi_hogsvm.inference import AsyncTTSEngine, SignLanguagePredictor
from sibi_hogsvm.inference.hand_detector import MediaPipeHandDetector
from sibi_hogsvm.inference.live import MODE_LETTER, MODE_WORD, LiveSignPipeline

FONT = cv2.FONT_HERSHEY_SIMPLEX
KEYS = "q keluar | m mute | 1/2 mode | SPASI | BACKSPACE | c | ENTER"
DEFAULT_MODEL_DIR = Path("artifacts/models/hogsvm-sibi-64-v1")


def roi_box(width: int, height: int, ratio: float = 0.7):
    """Kotak pandu statis; dipertahankan untuk fallback/uji overlay."""
    side = int(min(width, height) * ratio)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return x1, y1, x1 + side, y1 + side


def progress_width(x1: int, x2: int, progress: float) -> int:
    """Lebar bar dwell yang terisi (0..x2-x1)."""
    clamped = min(max(float(progress), 0.0), 1.0)
    return int((x2 - x1) * clamped)


def resolve_model(explicit: str | Path) -> Path | None:
    """Model dari path eksplisit, atau .joblib terbaru di artifacts/models."""
    path = Path(explicit)
    if path.is_dir() and (path / "model.joblib").is_file():
        return path / "model.joblib"
    if path.is_file():
        return path
    candidates = sorted(
        Path("artifacts/models").glob("*/model.joblib"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def draw_overlay(frame, box, top, progress, mode, muted, text, fps,
                 message: str | None = None):
    """Gambar bbox dinamis + label/confidence, atau status menunggu tangan."""
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        filled = progress_width(x1, x2, progress)
        cv2.rectangle(frame, (x1, y2 - 8), (x1 + filled, y2), (0, 255, 0), -1)
        cv2.putText(frame, f"Tahan gestur {progress * 100:.0f}%",
                    (x1, y2 + 22), FONT, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        if top:
            label, score = top[0]
            cv2.putText(frame, f"{label} {score * 100:.0f}%",
                        (x1, max(24, y1 - 12)), FONT, 0.8, (0, 255, 0), 2,
                        cv2.LINE_AA)
            cv2.putText(frame, label, (x2 + 20, y1 + 60), FONT, 2.0,
                        (0, 255, 0), 4, cv2.LINE_AA)
    else:
        height, width = frame.shape[:2]
        cv2.putText(frame, message or "Menunggu tangan...",
                    (max(10, width // 2 - 150), height // 2), FONT, 0.9,
                    (0, 255, 255), 2, cv2.LINE_AA)

    if top:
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
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR),
                        help="folder model atau path model.joblib")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--camera", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = Config.from_yaml(args.config)
    model_path = resolve_model(args.model_dir)
    if model_path is None:
        print("Model .joblib belum ada di artifacts/models.")
        print("Jalankan `make train` (atau `make train MANIFEST=...`) dulu.")
        return 2
    print(f"Model dimuat: {model_path}")

    predictor = SignLanguagePredictor(model_path, cfg.labels)
    try:
        detector = MediaPipeHandDetector()
    except RuntimeError as exc:
        print(exc)
        return 2
    tts = AsyncTTSEngine(rate=cfg.serve.tts_rate)
    pipeline = LiveSignPipeline(predictor, detector, cfg, tts=tts)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        detector.close()
        tts.close()
        print("Kamera tidak dapat diakses.")
        return 2

    stamps: deque[float] = deque(maxlen=30)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Frame kamera tidak dapat dibaca; keluar.")
                return 2
            state = pipeline.process(frame)
            stamps.append(time.perf_counter())
            fps = ((len(stamps) - 1) / (stamps[-1] - stamps[0])
                   if len(stamps) > 1 and stamps[-1] > stamps[0] else 0.0)
            draw_overlay(frame, state["box"], state["top"],
                         state["status"]["progress"], pipeline.mode,
                         pipeline.muted, pipeline.buffer.text(), fps,
                         message=state["message"])
            cv2.imshow("SIBI/ASL HOG-SVM · Demo Live", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return 0
            if key == ord("m"):
                pipeline.set_muted(not pipeline.muted)
            elif key == ord("1"):
                pipeline.mode = MODE_LETTER
            elif key == ord("2"):
                pipeline.mode = MODE_WORD
            elif key == ord(" "):
                if pipeline.mode == MODE_WORD:
                    pipeline.speak(pipeline.buffer.add_space(), "word")
            elif key == 8:
                pipeline.buffer.backspace()
            elif key == ord("c"):
                pipeline.buffer.clear()
            elif key == 13:
                pipeline.speak(pipeline.buffer.text(), "sentence")
    finally:
        capture.release()
        cv2.destroyAllWindows()
        detector.close()
        tts.close()


if __name__ == "__main__":
    raise SystemExit(main())

