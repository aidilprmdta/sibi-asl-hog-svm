"""Generate deterministic 24-class synthetic sign fixture data."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

LABELS = "A B C D E F G H I K L M N O P Q R S T U V W X Y".split()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data/synthetic")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    manifest = args.out / "manifest.csv"
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    angles = [0, 45, 90, 135]

    for signer_index in range(3):
        bias = (0, 20, -20)[signer_index]
        signer_dir = args.out / f"signer_{signer_index}"
        signer_dir.mkdir(parents=True, exist_ok=True)
        for class_index, label in enumerate(LABELS):
            position_index = class_index // 4
            grid_x = position_index % 3
            grid_y = position_index // 3
            center_x = 16 + grid_x * 16
            center_y = 16 + grid_y * 32
            angle = angles[class_index % 4]
            for sample_index in range(8):
                jitter_x = int(rng.integers(-2, 3))
                jitter_y = int(rng.integers(-2, 3))
                dx = int(round(10 * np.cos(np.deg2rad(angle))))
                dy = int(round(10 * np.sin(np.deg2rad(angle))))
                image = np.full((64, 64), 128 + bias, dtype=np.uint8)
                cv2.line(
                    image,
                    (center_x + jitter_x - dx, center_y + jitter_y - dy),
                    (center_x + jitter_x + dx, center_y + jitter_y + dy),
                    255,
                    3,
                    cv2.LINE_AA,
                )
                image = np.clip(
                    image.astype(np.int16) + rng.normal(0, 5, image.shape),
                    0,
                    255,
                ).astype(np.uint8)
                filename = f"{label}_{sample_index:03d}.png"
                path = signer_dir / filename
                cv2.imwrite(str(path), image)
                rows.append({
                    "path": path.relative_to(args.out).as_posix(),
                    "label": label,
                    "signer_id": f"signer_{signer_index}",
                    "dataset": "synthetic",
                })

    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["path", "label", "signer_id", "dataset"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Manifest: {manifest}")
    print(f"Gambar: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
