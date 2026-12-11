"""Generate deterministic synthetic 24-class sign fixtures (576 images)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

LABELS = [
    chr(code) for code in range(ord("A"), ord("Z") + 1)
    if chr(code) not in {"J", "Z"}
]
ANGLES = (0, 45, 90, 135)
SIGNER_BIAS = (0, 20, -20)
SAMPLES_PER_CLASS = 8
SIZE = 64
FIELDS = ["path", "label", "signer_id", "dataset"]


def _render(angle: int, center: tuple[int, int], bias: int,
            rng: np.random.Generator) -> np.ndarray:
    half = 10  # panjang garis 20 px
    dx = round(half * np.cos(np.deg2rad(angle)))
    dy = round(half * np.sin(np.deg2rad(angle)))
    jitter_x, jitter_y = (int(value) for value in rng.integers(-2, 3, size=2))
    cx, cy = center[0] + jitter_x, center[1] + jitter_y
    base = int(np.clip(128 + bias, 0, 255))
    image = np.full((SIZE, SIZE), base, dtype=np.uint8)
    cv2.line(
        image,
        (cx - dx, cy - dy),
        (cx + dx, cy + dy),
        255,
        3,
        cv2.LINE_AA,
    )
    noisy = image.astype(np.int16) + rng.normal(0, 5, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data/synthetic")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []

    for signer_index, bias in enumerate(SIGNER_BIAS):
        signer_dir = args.out / f"signer_{signer_index}"
        signer_dir.mkdir(parents=True, exist_ok=True)
        for class_index, label in enumerate(LABELS):
            position = class_index // 4           # grid 3x2
            center = (16 + (position % 3) * 16, 16 + (position // 3) * 32)
            angle = ANGLES[class_index % 4]
            for sample_index in range(SAMPLES_PER_CLASS):
                image = _render(angle, center, bias, rng)
                path = signer_dir / f"{label}_{sample_index:03d}.png"
                cv2.imwrite(str(path), image)
                rows.append({
                    "path": path.relative_to(args.out).as_posix(),
                    "label": label,
                    "signer_id": f"signer_{signer_index}",
                    "dataset": "synthetic",
                })

    _write_manifest(args.out / "manifest_valid.csv", rows)

    bad_label = [dict(row) for row in rows]
    bad_label[0]["label"] = "J"
    bad_label[1]["label"] = "Z"
    _write_manifest(args.out / "manifest_bad_label.csv", bad_label)

    _write_manifest(args.out / "manifest_duplicate.csv", rows + [rows[0]])

    missing_file = [dict(row) for row in rows]
    missing_file[0]["path"] = "signer_0/tidak_ada.png"
    _write_manifest(args.out / "manifest_missing_file.csv", missing_file)

    print(f"Manifest: {args.out / 'manifest_valid.csv'}")
    print(f"Gambar: {len(rows)}")
    print("Manifest negatif: manifest_bad_label.csv, manifest_duplicate.csv, "
          "manifest_missing_file.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

