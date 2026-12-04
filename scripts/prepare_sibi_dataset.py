"""Inventorize and prepare a local SIBI/ASL image dataset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2

ALLOWED_LABELS = set(
    "A B C D E F G H I K L M N O P Q R S T U V W X Y".split()
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_label(path: Path, root: Path) -> str | None:
    relative = path.relative_to(root)
    for part in relative.parts:
        label = part.upper()
        if label in ALLOWED_LABELS:
            return label
    for part in relative.parts:
        stem = path.stem.upper()
        if stem.startswith(part.upper()) and part.upper() in ALLOWED_LABELS:
            return part.upper()
    return None


def detect_signer(path: Path, root: Path, label: str) -> str:
    # Folder dataset/kelas bukan bukti identitas penutur. Jangan menebak
    # signer_id dari nama folder atau struktur file.
    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=Path("manifests/manifest_sibi.csv"))
    parser.add_argument("--report", type=Path,
                        default=Path("artifacts/reports/dataset_inventory.json"))
    args = parser.parse_args()

    root = args.input.resolve()
    if not root.is_dir():
        print(f"ERROR: folder tidak ditemukan: {root}")
        return 2

    images = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    rows = []
    unresolved = []
    formats = Counter()
    sizes = Counter()
    labels = Counter()
    signers = Counter()
    hashes = {}
    duplicate_hashes = Counter()

    for image_path in images:
        label = detect_label(image_path, root)
        if label is None:
            unresolved.append(str(image_path))
            continue
        signer = detect_signer(image_path, root, label)
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            unresolved.append(str(image_path))
            continue

        formats[image_path.suffix.lower()] += 1
        sizes[f"{image.shape[1]}x{image.shape[0]}"] += 1
        labels[label] += 1
        signers[signer] += 1

        digest = sha256(image_path)
        if digest in hashes:
            duplicate_hashes[digest] += 1
        else:
            hashes[digest] = str(image_path)

        try:
            relative = image_path.relative_to(Path.cwd()).as_posix()
        except ValueError:
            relative = str(image_path)
        rows.append({
            "path": relative,
            "label": label,
            "signer_id": signer,
            "dataset": "sibi",
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["path", "label", "signer_id", "dataset"]
        )
        writer.writeheader()
        writer.writerows(rows)

    signer_unknown = signers.pop("unknown", 0)
    report = {
        "input": str(root),
        "manifest": str(args.output),
        "image_count": len(rows),
        "labels": dict(sorted(labels.items())),
        "signers": dict(sorted(signers.items())),
        "unknown_signer_images": signer_unknown,
        "loso_available": signer_unknown == 0 and len(signers) >= 2,
        "formats": dict(sorted(formats.items())),
        "resolutions": dict(sizes.most_common()),
        "duplicate_image_count": sum(duplicate_hashes.values()),
        "unresolved_paths": unresolved,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["loso_available"]:
        print(
            "PERINGATAN: signer_id tidak lengkap. LOSO tidak dapat dijalankan "
            "sebagai evaluasi utama."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
