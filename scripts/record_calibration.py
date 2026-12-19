r"""Perekam data kalibrasi webcam: 30 ROI per huruf untuk 24 huruf statis.

ROI diambil dari kotak persegi MediaPipe Hands (padding 20%), jadi bentuknya
sama dengan ROI inferensi webcam. Di akhir sesi, manifest gabungan
``data/processed/manifest_combined.csv`` dibangun dari manifest sibi +
folder kalibrasi agar langsung bisa dipakai `make train`.

    python scripts\record_calibration.py
    python scripts\record_calibration.py --count 30 --camera 0
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sibi_hogsvm.config import STATIC_LABELS
from sibi_hogsvm.inference.hand_detector import MediaPipeHandDetector

FONT = cv2.FONT_HERSHEY_SIMPLEX
DEFAULT_OUT = Path("data/raw/webcam_calib/signer_webcam")
DEFAULT_MANIFEST = Path("data/processed/manifest_combined.csv")
SIBI_MANIFEST = Path("manifests/manifest_sibi.csv")
MANIFEST_COLUMNS = ["path", "label", "signer_id", "dataset"]


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--count", type=int, default=30,
                        help="target gambar per huruf")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--sibi-manifest", default=str(SIBI_MANIFEST))
    return parser.parse_args(argv)


def manifest_for_folder(folder: Path) -> list[dict]:
    """Baris manifest untuk semua gambar di folder signer_webcam."""
    rows = []
    for letter_dir in sorted(folder.iterdir()):
        label = letter_dir.name.upper()
        if label not in STATIC_LABELS or not letter_dir.is_dir():
            continue
        for image in sorted(letter_dir.iterdir()):
            if image.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            rows.append({
                "path": str(image.resolve()),
                "label": label,
                "signer_id": "signer_webcam",
                "dataset": "webcam_calib",
            })
    return rows


def write_combined_manifest(out_path: Path, webcam_rows: list[dict],
                            sibi_manifest: Path) -> int:
    """Gabungkan manifest sibi + kalibrasi; path webcam disimpan absolut."""
    rows = list(webcam_rows)
    if sibi_manifest.is_file():
        with sibi_manifest.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                path = Path(row["path"])
                rows.append({
                    "path": str(path if path.is_absolute()
                                else sibi_manifest.parent / path),
                    "label": row["label"],
                    "signer_id": row["signer_id"],
                    "dataset": row["dataset"],
                })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def draw_hud(frame, box, letter: str, count: int, target: int) -> None:
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Menunggu tangan...", (20, 40), FONT, 0.9,
                    (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Huruf: {letter}", (10, 30), FONT, 0.9,
                (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"{letter}: {count}/{target} foto", (10, 58), FONT,
                0.7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "SPACE=burst 5 | s=1 foto | n/p=huruf | q=keluar",
                (10, frame.shape[0] - 12), FONT, 0.5, (200, 200, 200), 1,
                cv2.LINE_AA)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    letters = list(STATIC_LABELS)
    counts = {
        letter: sum(1 for _ in (out_root / letter).glob("*"))
        for letter in letters
    }

    try:
        detector = MediaPipeHandDetector(segmentation=False)
    except RuntimeError as exc:
        print(exc)
        return 2
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        detector.close()
        print(f"Kamera tidak dapat diakses (index {args.camera}).")
        return 2

    index = 0
    captured = 0
    window = "Perekam Kalibrasi Webcam SIBI/ASL"
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Frame kamera tidak dapat dibaca; keluar.")
                return 2
            letter = letters[index]
            box = detector.detect_square(frame)
            draw_hud(frame, box, letter, counts[letter], args.count)
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                index = (index + 1) % len(letters)
                continue
            if key == ord("p"):
                index = (index - 1) % len(letters)
                continue
            if key not in (ord("s"), ord(" ")):
                continue
            burst = 5 if key == ord(" ") else 1
            out_dir = out_root / letter
            out_dir.mkdir(parents=True, exist_ok=True)
            for _ in range(burst):
                box = detector.detect_square(frame)
                if box is None:
                    print("Tangan belum terdeteksi; snapshot dilewati.")
                    break
                x1, y1, x2, y2 = box
                path = out_dir / f"{letter}_webcam_{counts[letter]:04d}.png"
                cv2.imwrite(str(path), frame[y1:y2, x1:x2])
                counts[letter] += 1
                captured += 1
                print(f"Disimpan: {path}")
                time.sleep(0.1)
                ok, frame = capture.read()
                if not ok:
                    break
            if key == ord(" "):
                index = (index + 1) % len(letters)
    finally:
        capture.release()
        cv2.destroyAllWindows()
        detector.close()

    rows = manifest_for_folder(out_root)
    total = write_combined_manifest(Path(args.manifest), rows,
                                    Path(args.sibi_manifest))
    print(f"Kalibrasi baru: {captured} gambar; total kalibrasi: {len(rows)}")
    print(f"Manifest gabungan ({total} baris): {args.manifest}")
    print("Latih ulang: python -m sibi_hogsvm.cli train "
          f"--manifest {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
