"""Ekstraksi HOG untuk Tahap 3: cache fitur sesuai konfigurasi resmi repo.

Memakai configs/default.yaml sebagai sumber konfigurasi tunggal (preprocess
64x64 grayscale + HOG 9 orientasi, 8x8 px/cell, 2x2 cell/block, L2-Hys).
Cache .npy mengikuti pola scripts/cache_hog_features.py. Gambar asli tidak
diubah. Ekstraksi deterministik (skimage hog, tanpa random state).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np

from sibi_hogsvm.config import Config
from sibi_hogsvm.features import extract_hog
from sibi_hogsvm.preprocess import preprocess_image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="manifests/manifest_sibi2.csv")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", type=Path,
                        default=Path("data/processed/hog_features"))
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    with open(args.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    hog_payload = json.dumps({
        "preprocess": cfg.preprocess.model_dump(),
        "hog": cfg.hog.model_dump(),
    }, sort_keys=True)
    config_hash = hashlib.sha256(hog_payload.encode("utf-8")).hexdigest()[:12]
    args.output.mkdir(parents=True, exist_ok=True)
    out_x = args.output / f"hog_{cfg.preprocess.size}_{config_hash}_X.npy"
    out_y = args.output / f"hog_{cfg.preprocess.size}_{config_hash}_y.npy"
    meta = args.output / f"hog_{cfg.preprocess.size}_{config_hash}_meta.json"

    if out_x.is_file() and out_y.is_file():
        print(f"Cache sudah ada: {out_x}")
        return 0

    features = []
    labels = []
    start = time.perf_counter()
    for i, row in enumerate(rows):
        image = cv2.imread(row["path"], cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Gambar tidak dapat dibaca: {row['path']}")
        gray = preprocess_image(image, cfg.preprocess)
        features.append(extract_hog(gray, cfg.hog))
        labels.append(row["label"])
        if (i + 1) % 240 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
    elapsed = time.perf_counter() - start

    X = np.asarray(features, dtype=np.float32)
    np.save(out_x, X)
    np.save(out_y, np.asarray(labels, dtype=str))
    meta.write_text(json.dumps({
        "config_hash": config_hash,
        "manifest": args.manifest,
        "rows": len(rows),
        "feature_shape": list(X.shape),
        "dtype": str(X.dtype),
        "hog_seconds": round(elapsed, 2),
        "hog_ms_per_image": round(elapsed / len(rows) * 1000, 3),
        "preprocess": cfg.preprocess.model_dump(),
        "hog": cfg.hog.model_dump(),
    }, indent=2), encoding="utf-8")
    print(f"Cache disimpan: {out_x}")
    print(f"Bentuk fitur: {X.shape}, dtype {X.dtype}")
    print(f"Waktu HOG: {elapsed:.1f}s ({elapsed / len(rows) * 1000:.1f} ms/gambar)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
