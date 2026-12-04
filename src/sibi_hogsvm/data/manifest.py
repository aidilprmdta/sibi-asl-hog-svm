"""Validation helpers for the standard project manifest."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2

from ..config import Config


class ManifestError(ValueError):
    pass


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
        allowed = set(Config().labels)
        base_dir = manifest_path.parent

        for line_number, row in enumerate(reader, start=2):
            raw_path = (row["path"] or "").strip()
            label = (row["label"] or "").strip().upper()
            signer_id = (row["signer_id"] or "").strip()
            dataset = (row["dataset"] or "").strip()

            if not raw_path:
                raise ManifestError(f"Baris {line_number}: path kosong")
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

            rows.append({
                "path": str(image_path),
                "label": label,
                "signer_id": signer_id,
                "dataset": dataset,
            })

    if not rows:
        raise ManifestError("Manifest tidak memiliki baris data")
    return rows
