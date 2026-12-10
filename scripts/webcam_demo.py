"""Demo webcam interaktif untuk model HOG-SVM.

Pemakaian:
    python scripts/webcam_demo.py
    python scripts/webcam_demo.py --model outputs/models/svm_model.joblib --camera 0

Kotak ROI di tengah frame menempatkan tangan; crop ROI diproses dengan
``preprocess_image`` + ``extract_hog_features`` yang sama persis dengan
training. Tombol: q = keluar, s = simpan ROI sebagai sampel uji.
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

from features.hog_extractor import extract_hog_features  # noqa: E402
from preprocessing.image_processor import preprocess_image  # noqa: E402
from utils import load_config  # noqa: E402

DEFAULT_MODEL_PATH = Path("outputs/models/svm_model.joblib")
DEFAULT_SAVE_DIR = Path("outputs/samples")
DEFAULT_ROI_SIZE = 300
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_model(path: str | Path):
    """Muat model joblib (payload dict dari svm_trainer) dan daftar kelasnya."""
    import joblib

    payload = joblib.load(path)
    model = payload["model"] if isinstance(payload, dict) else payload
    if not hasattr(model, "predict_proba"):
        raise SystemExit(
            "Model tidak mendukung predict_proba; latih ulang dengan "
            "probability=True (svm_trainer sudah begitu).")
    return model, list(model.classes_)


def roi_bounds(frame_width: int, frame_height: int,
               roi_size: int) -> tuple:
    """Koordinat (x1, y1, x2, y2) kotak ROI di tengah frame (dipotong bila ROI
    lebih besar dari frame)."""
    x1 = max(0, (frame_width - roi_size) // 2)
    y1 = max(0, (frame_height - roi_size) // 2)
    x2 = min(frame_width, x1 + roi_size)
    y2 = min(frame_height, y1 + roi_size)
    return x1, y1, x2, y2


def process_roi(roi: np.ndarray, model, classes, config) -> tuple:
    """ROI -> preprocess -> HOG -> predict_proba; kembalikan (top3, ms).

    top3 berupa list [(label, confidence), ...] terurut menurun, maksimal 3.
    """
    start = time.perf_counter()
    processed = preprocess_image(roi, config)
    features = extract_hog_features(processed, config)
    proba = model.predict_proba(features.reshape(1, -1))[0]
    order = np.argsort(proba)[::-1][:3]
    top3 = [(str(classes[index]), float(proba[index])) for index in order]
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return top3, elapsed_ms


def draw_overlay(frame: np.ndarray, roi_box, top3, fps: float,
                 processing_ms: float) -> np.ndarray:
    """Gambar kotak ROI, top-3 prediksi, FPS, dan waktu proses pada frame."""
    x1, y1, x2, y2 = roi_box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, "Letakkan tangan di dalam kotak",
                (x1, max(15, y1 - 10)), FONT, 0.5, (0, 255, 0), 1,
                cv2.LINE_AA)
    for rank, (label, confidence) in enumerate(top3):
        color = (0, 255, 0) if rank == 0 else (255, 255, 255)
        cv2.putText(frame, f"{rank + 1}. {label}  {confidence * 100:.1f}%",
                    (10, 30 + rank * 28), FONT, 0.8, color, 2, cv2.LINE_AA)
    height, width = frame.shape[:2]
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, height - 40), FONT, 0.6,
                (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Process: {processing_ms:.1f} ms", (10, height - 12),
                FONT, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "q: keluar | s: simpan ROI",
                (max(0, width - 240), height - 12), FONT, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH),
                        help="Path model joblib hasil svm_trainer")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--roi-size", type=int, default=DEFAULT_ROI_SIZE)
    parser.add_argument("--save-dir", default=str(DEFAULT_SAVE_DIR))
    parser.add_argument("--mirror", action="store_true",
                        help="Cermin frame (mengubah tangan kanan/kiri)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model, classes = load_model(args.model)
    print(f"Model dimuat: {args.model} ({len(classes)} kelas)")

    capture = cv2.VideoCapture(args.camera)
    if not capture.is_opened():
        raise SystemExit(f"Kamera tidak dapat dibuka (index {args.camera})")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    stamps = deque(maxlen=30)
    print("Kontrol: q = keluar, s = simpan ROI sebagai sampel uji")
    while True:
        ok, frame = capture.read()
        if not ok:
            print("Frame tidak dapat dibaca; keluar.")
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        box = roi_bounds(width, height, args.roi_size)
        x1, y1, x2, y2 = box
        roi = frame[y1:y2, x1:x2]

        top3, processing_ms = process_roi(roi, model, classes, config)
        stamps.append(time.perf_counter())
        fps = ((len(stamps) - 1) / (stamps[-1] - stamps[0])
               if len(stamps) > 1 and stamps[-1] > stamps[0] else 0.0)

        draw_overlay(frame, box, top3, fps, processing_ms)
        cv2.imshow("SIBI/ASL HOG-SVM Webcam Demo", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            path = save_dir / (
                f"sample_{time.strftime('%Y%m%d_%H%M%S')}_{top3[0][0]}.png")
            cv2.imwrite(str(path), roi)
            print(f"ROI disimpan: {path}")

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
