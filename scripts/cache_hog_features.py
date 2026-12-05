"""Build a HOG feature cache from a manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np

from sibi_hogsvm.config import Config
from sibi_hogsvm.data.manifest import (
    ManifestError,
    manifest_fingerprint,
    read_manifest,
)
from sibi_hogsvm.features import extract_hog
from sibi_hogsvm.preprocess import to_gray_square


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", type=Path,
                        default=Path("data/processed/hog_features"))
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    try:
        rows = read_manifest(args.manifest)
    except ManifestError as exc:
        print(f"ERROR: {exc}")
        return 2

    hog_payload = json.dumps({
        "preprocess": cfg.preprocess.model_dump(),
        "hog": cfg.hog.model_dump(),
    }, sort_keys=True)
    config_hash = hashlib.sha256(hog_payload.encode("utf-8")).hexdigest()[:12]
    data_hash = manifest_fingerprint(rows)
    args.output.mkdir(parents=True, exist_ok=True)

    features = []
    labels = []
    signers = []
    for row in rows:
        image = cv2.imread(row["path"], cv2.IMREAD_UNCHANGED)
        gray = to_gray_square(image, cfg.preprocess.size)
        features.append(extract_hog(gray, cfg.hog))
        labels.append(row["label"])
        signers.append(row["signer_id"])

    X = np.asarray(features, dtype=np.float32)
    stem = f"hog_{cfg.preprocess.size}_{config_hash}"
    np.save(args.output / f"{stem}_X.npy", X)
    np.save(args.output / f"{stem}_y.npy",
            np.asarray(labels, dtype=str))
    np.save(args.output / f"{stem}_groups.npy",
            np.asarray(signers, dtype=str))
    (args.output / f"{stem}_config.json").write_text(
        json.dumps({
            "config_hash": config_hash,
            "manifest_hash": data_hash,
            "rows": len(rows),
            "feature_shape": list(X.shape),
            "dtype": str(X.dtype),
            "preprocess": cfg.preprocess.model_dump(),
            "hog": cfg.hog.model_dump(),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Cache disimpan: {args.output / (stem + '_X.npy')}")
    print(f"Bentuk fitur: {X.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
