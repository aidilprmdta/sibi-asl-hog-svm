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
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sibi_hogsvm.config import Config
from sibi_hogsvm.features import extract_hog
from sibi_hogsvm.inference import AsyncTTSEngine, SignLanguagePredictor
from sibi_hogsvm.inference.hand_detector import MediaPipeHandDetector
from sibi_hogsvm.inference.live import MODE_LETTER, MODE_WORD, LiveSignPipeline
FONT = cv2.FONT_HERSHEY_SIMPLEX
KEYS = ("q keluar | m mute | 1/2 mode | SPASI | BACKSPACE | c | ENTER | "
        "D debug | S snapshot | F flip | B latar")
DEFAULT_MODEL_DIR = Path("artifacts/models/hogsvm-sibi-64-v1")
DEFAULT_DEBUG_DIR = Path("outputs/debug")
PIP_SIZE = 160
DEBUG_FILES = ("debug_raw_roi.png", "debug_preprocessed.png", "debug_hog.png")
SNAPSHOT_FILES = ("webcam_roi_raw.png", "webcam_preprocessed.png")
# Mode pembersihan latar ROI; nama dipakai di terminal dan overlay.
CLEAN_MODES = ("none", "skin_hsv", "mediapipe_mask")
CLEAN_BACKGROUND = {"none": None, "skin_hsv": 0, "mediapipe_mask": 255}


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


def hog_visualization(preprocessed, config) -> np.ndarray | None:
    """Visualisasi HOG 8-bit dari citra praproses yang masuk ke SVM."""
    if preprocessed is None:
        return None
    _, hog_image = extract_hog(preprocessed, config.hog, visualize=True)
    return cv2.normalize(hog_image, None, 0, 255, cv2.NORM_MINMAX).astype(
        np.uint8
    )


def image_stats(image) -> dict:
    """shape, dtype, min/max/mean piksel; nilai pembanding dengan dataset asli."""
    return {
        "shape": image.shape,
        "dtype": image.dtype,
        "min": int(image.min()),
        "max": int(image.max()),
        "mean": float(image.mean()),
    }


def format_stats(stats: dict) -> str:
    return (f"shape={stats['shape']} dtype={stats['dtype']} "
            f"min={stats['min']} max={stats['max']} mean={stats['mean']:.2f}")


def save_debug_artifacts(roi, preprocessed, hog_image,
                         out_dir: str | Path = DEFAULT_DEBUG_DIR) -> list[Path]:
    """Tulis ROI mentah, hasil praproses, dan visualisasi HOG ke folder debug."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, image in zip(DEBUG_FILES, (roi, preprocessed, hog_image)):
        if image is None:
            continue
        path = out / name
        if cv2.imwrite(str(path), image):
            written.append(path)
    return written


def draw_pip(frame: np.ndarray, preprocessed,
             size: int = PIP_SIZE) -> np.ndarray:
    """Tempel pratinjau input HOG sebagai Picture-in-Picture di pojok kanan."""
    if preprocessed is None:
        return frame
    pip = cv2.resize(preprocessed, (size, size),
                     interpolation=cv2.INTER_NEAREST)
    pip = cv2.cvtColor(pip, cv2.COLOR_GRAY2BGR)
    height, width = frame.shape[:2]
    x1 = max(0, width - size - 10)
    y1 = 10
    x2 = min(width, x1 + size)
    y2 = min(height, y1 + size)
    frame[y1:y2, x1:x2] = pip[:y2 - y1, :x2 - x1]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
    cv2.putText(frame, "input HOG", (x1, min(height - 4, y2 + 16)), FONT,
                0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_jitter_box(frame: np.ndarray, box, color=(255, 0, 255)):
    """Kotak tipis di sekitar bbox MediaPipe: ketebalan landmark (skala 64x64).

    Kalau tepi kotak ini tipis, landmark tangan mengecil di input HOG dan
    prediksi bergeser dari gestur.
    """
    if box is None:
        return frame
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    return frame


def print_model_metadata(predictor) -> dict:
    """Cetak asal dataset, jumlah sampel latih, CV, dan kelas model aktif."""
    info = predictor.describe()
    trained_on = ", ".join(info["trained_on"]) or "tidak tercatat"
    samples = info["trained_samples"]
    cv_score = info["cv_macro_f1"]
    print("Metadata model:")
    print(f"  trained_on   : {trained_on}")
    print(f"  sampel latih : {samples if samples is not None else 'tidak tercatat'}")
    print("  CV macro-F1  : "
          + (f"{float(cv_score):.4f}" if cv_score is not None
             else "tidak tercatat"))
    print(f"  classes_ ({len(info['classes'])}): {''.join(info['classes'])}")
    return info


def draw_overlay(frame, box, top, progress, mode, muted, text, fps,
                 message: str | None = None, status: str = ""):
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
    if status:
        cv2.putText(frame, status, (10, 200), FONT, 0.5, (0, 255, 255), 1,
                    cv2.LINE_AA)
    cv2.putText(frame, KEYS, (max(0, width - 680), height - 12), FONT, 0.45,
                (200, 200, 200), 1, cv2.LINE_AA)
    return frame


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR),
                        help="folder model atau path model.joblib")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--debug-roi", action="store_true",
                        help="aktifkan PiP input HOG + simpan 3 gambar saat D")
    parser.add_argument("--debug-dir", default=str(DEFAULT_DEBUG_DIR))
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
    print_model_metadata(predictor)
    debug = bool(args.debug_roi or cfg.serve.debug_roi)
    if debug:
        print(f"Mode debug ROI aktif: tekan D untuk menyimpan "
              f"{', '.join(DEBUG_FILES)} ke {args.debug_dir}")
    # Background masking di jalankan saat inferensi (bukan training) agar ROI
    # webcam punya latar polos; mode & warna dari config default.yaml.
    cleanup_mode = cfg.preprocess.background_mode
    if cleanup_mode == "skin_hsv":
        detector.segmentation = False
    cleanup = cleanup_mode if cleanup_mode in CLEAN_MODES else CLEAN_MODES[0]
    flipped = False
    try:
        detector = MediaPipeHandDetector(
            background=cfg.serve.hand_background
        )
    except RuntimeError as exc:
        print(exc)
        return 2
    tts = AsyncTTSEngine(rate=cfg.serve.tts_rate,
                         backend=cfg.serve.tts_backend)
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
            if flipped:
                frame = cv2.flip(frame, 1)
            # Mode latar hanya menyentuh ROI di pipeline, bukan frame kamera.
            detector.background = CLEAN_BACKGROUND[cleanup]
            state = pipeline.process(frame)
            stamps.append(time.perf_counter())
            fps = ((len(stamps) - 1) / (stamps[-1] - stamps[0])
                   if len(stamps) > 1 and stamps[-1] > stamps[0] else 0.0)
            draw_overlay(frame, state["box"], state["top"],
                         state["status"]["progress"], pipeline.mode,
                         pipeline.muted, pipeline.buffer.text(), fps,
                         message=state["message"],
                         status=f"Latar: {cleanup} | Flip: "
                                f"{'ya' if flipped else 'tidak'}")
            draw_jitter_box(frame, state["box"])
            draw_pip(frame, state.get("preprocessed"))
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
            elif key in (ord("d"), ord("D")):
                hog_image = hog_visualization(state.get("preprocessed"),
                                              predictor.config)
                written = save_debug_artifacts(
                    state.get("roi"), state.get("preprocessed"), hog_image,
                    args.debug_dir,
                )
                if written:
                    print("Debug ROI disimpan: "
                          + ", ".join(str(path) for path in written))
                else:
                    print("Tidak ada ROI tersimpan; tangan belum terdeteksi.")
            elif key in (ord("s"), ord("S")):
                preprocessed = state.get("preprocessed")
                roi = state.get("roi")
                if preprocessed is None or roi is None:
                    print("Snapshot dilewati; tangan belum terdeteksi.")
                else:
                    out = Path(args.debug_dir)
                    out.mkdir(parents=True, exist_ok=True)
                    for name, image in zip(SNAPSHOT_FILES, (roi, preprocessed)):
                        cv2.imwrite(str(out / name), image)
                    print(f"Snapshot: {out / SNAPSHOT_FILES[0]}, "
                          f"{out / SNAPSHOT_FILES[1]}")
                    print(f"  ROI mentah : {format_stats(image_stats(roi))}")
                    print(f"  Praproses  : "
                          f"{format_stats(image_stats(preprocessed))}")
                    print(f"  Pembanding : {out / 'dataset_sample_C.png'}")
            elif key in (ord("f"), ord("F")):
                flipped = not flipped
                print(f"Flip horizontal: {'aktif' if flipped else 'nonaktif'}")
            elif key in (ord("b"), ord("B")):
                index = CLEAN_MODES.index(cleanup)
                cleanup = CLEAN_MODES[(index + 1) % len(CLEAN_MODES)]
                print(f"Mode latar ROI: {cleanup}")
            elif key == 13:
                pipeline.speak(pipeline.buffer.text(), "sentence")
    finally:
        capture.release()
        cv2.destroyAllWindows()
        detector.close()
        tts.close()


if __name__ == "__main__":
    raise SystemExit(main())

