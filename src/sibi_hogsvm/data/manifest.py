"""Validation helpers for the standard project manifest."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import cv2

from ..config import Config


class ManifestError(ValueError):
    pass


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_fingerprint(rows: list[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        image_hash = file_hash(Path(row["path"]))
        payload = "\0".join(
            (image_hash, row["label"], row["signer_id"], row["dataset"])
        )
        digest.update(payload.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"path", "label", "signer_id", "dataset"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ManifestError(
                f"Kolom manifest wajib hilang: {', '.join(sorted(missing))}"
            )

        rows = []
        seen_paths: set[str] = set()
        seen_hashes: set[str] = set()
        allowed = set(Config().labels)
        base_dir = manifest_path.parent

        for line_number, row in enumerate(reader, start=2):
            raw_path = (row["path"] or "").strip()
            label = (row["label"] or "").strip().upper()
            signer_id = (row["signer_id"] or "").strip()
            dataset = (row["dataset"] or "").strip()

            if not raw_path:
                raise ManifestError(f"Baris {line_number}: path kosong")
            if not label:
                raise ManifestError(f"Baris {line_number}: label kosong")
            if raw_path in seen_paths:
                raise ManifestError(
                    f"Baris {line_number}: path duplikat: {raw_path}"
                )
            seen_paths.add(raw_path)
            if label not in allowed:
                raise ManifestError(
                    f"Baris {line_number}: label tidak valid: {row['label']}"
                )
            if not signer_id:
                raise ManifestError(
                    f"Baris {line_number}: signer_id kosong"
                )
            if not dataset:
                raise ManifestError(
                    f"Baris {line_number}: dataset kosong"
                )

            image_path = Path(raw_path)
            if not image_path.is_absolute():
                image_path = base_dir / image_path
            if not image_path.is_file():
                raise ManifestError(
                    f"Baris {line_number}: file tidak ditemukan: {raw_path}"
                )
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ManifestError(
                    f"Baris {line_number}: file bukan gambar yang dapat dibaca: {raw_path}"
                )
            digest = file_hash(image_path)
            if digest in seen_hashes:
                raise ManifestError(
                    f"Baris {line_number}: isi file duplikat: {raw_path}"
                )
            seen_hashes.add(digest)

            rows.append({
                "path": str(image_path),
                "label": label,
                "signer_id": signer_id,
                "dataset": dataset,
            })

    if not rows:
        raise ManifestError("Manifest tidak memiliki baris data")
    return rows
