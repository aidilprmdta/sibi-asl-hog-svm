"""Perekam dataset mandiri berbasis webcam untuk label penutur kustom.

Karena dataset publik umumnya tidak mencantumkan identitas penutur, skrip ini
mereka dataset baru dengan ``signer_id`` terkontrol:

    python scripts/collect_dataset.py
    python scripts/collect_dataset.py --dataset sibi_custom --signer signer_01

Struktur keluaran: data/raw/{dataset_name}/{signer_id}/{huruf}/ untuk 24 huruf
statis (A-I, K-Y). Tombol: SPACE = burst 30 frame (jeda 100 ms), s = satu foto,
n/p = ganti huruf, q = keluar. Log persetujuan partisipan disimpan ke
consent_log.csv (tanpa data pribadi). Di akhir sesi manifest.csv untuk semua
penutur dibangun ulang otomatis di folder dataset.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.dataset_loader import IMAGE_SUFFIXES, STATIC_CLASSES

DEFAULT_ROOT = Path("data/raw")
DEFAULT_BURST_COUNT = 30
DEFAULT_BURST_INTERVAL_MS = 100
FONT = cv2.FONT_HERSHEY_SIMPLEX
CONSENT_COLUMNS = ["session_id", "start_time", "end_time", "dataset_name",
                   "signer_id", "consent", "images_captured", "storage_path"]
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


def sanitize_token(value: str, field: str) -> str:
    """Validasi token path (signer_id/dataset_name): huruf, angka, '-', '_'."""
    token = value.strip()
    if not TOKEN_PATTERN.fullmatch(token):
        raise SystemExit(
            f"{field} tidak valid: {value!r}. Gunakan huruf, angka, '-' atau '_'.")
    return token


def prompt_session(args) -> tuple:
    """Ambil (signer_id, dataset_name) dari argumen atau input interaktif."""
    signer = args.signer if args.signer else input("signer_id (mis. signer_01): ")
    dataset = (args.dataset if args.dataset
               else input("dataset_name (mis. sibi_custom): "))
    return (sanitize_token(signer, "signer_id"),
            sanitize_token(dataset, "dataset_name"))


def ask_consent(args) -> bool:
    """Konfirmasi persetujuan partisipan; tanpa persetujuan, perekaman batal."""
    if args.consent is not None:
        return args.consent.strip().lower() in ("y", "yes", "true", "1")
    print("Etika penelitian: data yang disimpan hanya gambar tangan (ROI) "
          "tanpa nama atau data pribadi partisipan.")
    answer = input("Partisipan menyetujui perekaman untuk penelitian? "
                   "[y/n]: ").strip().lower()
    return answer in ("y", "yes")


def prepare_letter_dirs(root, dataset_name: str, signer_id: str,
                        letters) -> dict:
    """Buat data/raw/{dataset}/{signer}/{huruf}/ untuk semua huruf statis."""
    base = Path(root) / dataset_name / signer_id
    dirs = {}
    for letter in letters:
        letter_dir = base / letter
        letter_dir.mkdir(parents=True, exist_ok=True)
        dirs[letter] = letter_dir
    return dirs


def count_images(directory: Path) -> int:
    """Jumlah file gambar yang sudah ada di folder huruf."""
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.iterdir()
               if path.suffix.lower() in IMAGE_SUFFIXES)


def sample_path(letter_dir: Path, letter: str, signer_id: str,
                index: int) -> Path:
    """Nama file berikutnya; geser index bila nama sudah terpakai."""
    while True:
        path = Path(letter_dir) / f"{letter}_{signer_id}_{index:04d}.png"
        if not path.exists():
            return path
        index += 1


def append_consent_row(path, row: dict) -> Path:
    """Tambahkan satu baris log persetujuan/metadata sesi (tanpa data pribadi)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CONSENT_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return path


def update_consent_row(path, session_id: str, updates: dict) -> None:
    """Perbarui baris sesi tertentu (mis. waktu selesai dan jumlah gambar)."""
    path = Path(path)
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        if row.get("session_id") == session_id:
            row.update({key: str(value) for key, value in updates.items()})
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CONSENT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(dataset_root) -> Path:
    """Bangun ulang manifest.csv untuk semua penutur di folder dataset.

    Path relatif terhadap lokasi manifest sehingga bisa dipakai langsung oleh
    ``sibi-hogsvm ingest``. Folder non-huruf (mis. J/Z) dan non-gambar dilewati.
    """
    dataset_root = Path(dataset_root)
    allowed = set(STATIC_CLASSES)
    rows = []
    for signer_dir in sorted(dataset_root.iterdir()):
        if not signer_dir.is_dir():
            continue  # consent_log.csv dan berkas lain dilewati
        for letter_dir in sorted(signer_dir.iterdir()):
            label = letter_dir.name.upper()
            if label not in allowed or not letter_dir.is_dir():
                continue
            for image in sorted(letter_dir.iterdir()):
                if image.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                rows.append({
                    "path": image.relative_to(dataset_root).as_posix(),
                    "label": label,
                    "signer_id": signer_dir.name,
                    "dataset": dataset_root.name,
                })
    manifest = dataset_root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["path", "label", "signer_id", "dataset"])
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def capture_burst(read_frame, roi_box, out_dir, letter: str, signer_id: str,
                  start_index: int, count: int, interval_ms: int,
                  show=None) -> list:
    """Ambil ``count`` ROI beruntun dengan jeda ``interval_ms``.

    ``read_frame`` mengembalikan frame BGR atau None (kamera habis). ``show``
    opsional dipanggil dengan (frame, jumlah_terambil, total) untuk HUD live.
    """
    x1, y1, x2, y2 = roi_box
    saved = []
    for index in range(count):
        frame = read_frame()
        if frame is None:
            break
        roi = frame[y1:y2, x1:x2]
        path = sample_path(out_dir, letter, signer_id, start_index + len(saved))
        cv2.imwrite(str(path), roi)
        saved.append(path)
        if show is not None:
            show(frame, len(saved), count)
        if interval_ms and index < count - 1:
            time.sleep(interval_ms / 1000.0)
    return saved


def draw_hud(frame: np.ndarray, roi_box, letter: str, letter_count: int,
             total_count: int, session_label: str,
             burst_progress=None) -> np.ndarray:
    """HUD: kotak ROI, huruf target, counter, sesi, progres burst, tombol."""
    x1, y1, x2, y2 = roi_box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"Huruf target: {letter}", (10, 30), FONT, 0.9,
                (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"{letter}: {letter_count} foto", (10, 58), FONT, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Total: {total_count} foto", (10, 82), FONT, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Sesi: {session_label}", (10, 106), FONT, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    if burst_progress is not None:
        done, total = burst_progress
        cv2.putText(frame, f"BURST {done}/{total}", (x1, max(16, y1 - 12)),
                    FONT, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Letakkan tangan di dalam kotak",
                    (x1, max(16, y1 - 12)), FONT, 0.5, (0, 255, 0), 1,
                    cv2.LINE_AA)
    height, _width = frame.shape[:2]
    cv2.putText(frame,
                "SPACE=burst | s=satu foto | n/p=huruf | q=keluar",
                (10, height - 12), FONT, 0.5, (200, 200, 200), 1,
                cv2.LINE_AA)
    return frame


def roi_bounds(frame_width: int, frame_height: int, roi_size: int) -> tuple:
    """Kotak ROI di tengah frame, dipotong bila lebih besar dari frame."""
    x1 = max(0, (frame_width - roi_size) // 2)
    y1 = max(0, (frame_height - roi_size) // 2)
    return (x1, y1, min(frame_width, x1 + roi_size),
            min(frame_height, y1 + roi_size))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--dataset", default=None,
                        help="dataset_name; jika kosong ditanya interaktif")
    parser.add_argument("--signer", default=None,
                        help="signer_id; jika kosong ditanya interaktif")
    parser.add_argument("--consent", default=None,
                        help="'y'/'n' untuk melewati prompt persetujuan")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--roi-size", type=int, default=300)
    parser.add_argument("--burst-count", type=int, default=DEFAULT_BURST_COUNT)
    parser.add_argument("--burst-interval-ms", type=int,
                        default=DEFAULT_BURST_INTERVAL_MS)
    parser.add_argument("--mirror", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    signer_id, dataset_name = prompt_session(args)
    if not ask_consent(args):
        raise SystemExit("Perekaman dibatalkan: persetujuan tidak diberikan.")

    letters = list(STATIC_CLASSES)
    dirs = prepare_letter_dirs(args.root, dataset_name, signer_id, letters)
    log_path = Path(args.root) / dataset_name / "consent_log.csv"
    session = {
        "session_id": uuid4().hex[:12],
        "start_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "end_time": "",
        "dataset_name": dataset_name,
        "signer_id": signer_id,
        "consent": "yes",
        "images_captured": 0,
        "storage_path": str(Path(args.root) / dataset_name / signer_id),
    }
    append_consent_row(log_path, session)
    counts = {letter: count_images(dirs[letter]) for letter in letters}
    print(f"Sesi {session['session_id']}: {dataset_name}/{signer_id}")
    print(f"Gambar lama di folder: {sum(counts.values())}")
    print("Kontrol: SPACE=burst, s=satu foto, n/p=huruf, q=keluar")

    capture = cv2.VideoCapture(args.camera)
    if not capture.is_opened():
        update_consent_row(log_path, session["session_id"],
                           {"end_time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        raise SystemExit(f"Kamera tidak dapat dibuka (index {args.camera})")

    index = 0
    captured = 0
    window = "Perekam Dataset SIBI/ASL"

    def read_frame():
        ok, frame = capture.read()
        if not ok:
            return None
        return cv2.flip(frame, 1) if args.mirror else frame

    def show_burst(frame, done, total):
        preview = frame.copy()
        box = roi_bounds(preview.shape[1], preview.shape[0], args.roi_size)
        draw_hud(preview, box, letters[index], counts[letters[index]],
                 sum(counts.values()), f"{signer_id}/{dataset_name}",
                 burst_progress=(done, total))
        cv2.imshow(window, preview)
        cv2.waitKey(max(1, args.burst_interval_ms))

    while True:
        frame = read_frame()
        if frame is None:
            print("Frame tidak dapat dibaca; sesi berhenti.")
            break
        box = roi_bounds(frame.shape[1], frame.shape[0], args.roi_size)
        letter = letters[index]
        draw_hud(frame, box, letter, counts[letter], sum(counts.values()),
                 f"{signer_id}/{dataset_name}")
        cv2.imshow(window, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("n"):
            index = (index + 1) % len(letters)
        elif key == ord("p"):
            index = (index - 1) % len(letters)
        elif key == ord("s"):
            x1, y1, x2, y2 = box
            path = sample_path(dirs[letter], letter, signer_id, counts[letter])
            cv2.imwrite(str(path), frame[y1:y2, x1:x2])
            counts[letter] += 1
            captured += 1
            print(f"Disimpan: {path}")
        elif key == ord(" "):
            saved = capture_burst(read_frame, box, dirs[letter], letter,
                                  signer_id, counts[letter],
                                  args.burst_count, args.burst_interval_ms,
                                  show=show_burst)
            counts[letter] = count_images(dirs[letter])
            captured += len(saved)
            print(f"Burst {len(saved)} frame -> {dirs[letter]}")
            index = (index + 1) % len(letters)

    capture.release()
    cv2.destroyAllWindows()
    session["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    session["images_captured"] = captured
    update_consent_row(log_path, session["session_id"],
                       {"end_time": session["end_time"],
                        "images_captured": captured})
    manifest_path = write_manifest(Path(args.root) / dataset_name)
    print(f"Sesi selesai: {captured} gambar baru. Log: {log_path}")
    print(f"Manifest: {manifest_path} (jalankan make ingest dengan path ini)")


if __name__ == "__main__":
    main()
