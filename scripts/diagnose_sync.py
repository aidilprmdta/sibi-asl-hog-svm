r"""Diagnosa sinkronisasi metrik: dataset asli vs sampel yang masuk ke SVM.

Membandingkan prediksi ``SignLanguagePredictor`` pada gambar dataset asli
(dari manifest model di ``artifacts/models/``) dengan statistik citra hasil
``preprocess_image()``, untuk menemukan sumber prediksi meleset di webcam.

    python scripts\diagnose_sync.py
    python scripts\diagnose_sync.py --model-dir artifacts\models\hogsvm-sibi-64-v1
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sibi_hogsvm.inference import SignLanguagePredictor

LABELS = ("A", "B", "C", "L", "O")
SAMPLES_PER_LABEL = 2
DEBUG_DIR = Path("outputs/debug")
DUMP_SAMPLE = "C"
DUMP_FILE = "dataset_sample_C.png"


def resolve_model_dir(explicit: str | Path) -> Path | None:
    """Folder model dari argumen, atau model .joblib terbaru di artifacts/models."""
    path = Path(explicit)
    candidates = [path] if (path / "model.joblib").is_file() else []
    candidates += [
        candidate.parent for candidate in sorted(
            Path("artifacts/models").glob("*/model.joblib"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
    ]
    return candidates[0] if candidates else None


def resolve_manifest(explicit: str | Path | None) -> Path | None:
    """Manifest dataset sibi: argumen, atau default proyek (dipakai `make train`)."""
    path = Path(explicit) if explicit is not None else Path(
        "manifests/manifest_sibi.csv"
    )
    return path if path.is_file() else None


def manifest_paths(manifest: Path, labels=LABELS) -> dict[str, list[str]]:
    """Path gambar per label dari manifest; path relatif ke lokasi manifest."""
    grouped: dict[str, list[str]] = {label: [] for label in labels}
    base = manifest.parent
    with manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            label = (row.get("label") or "").strip().upper()
            if label not in grouped:
                continue
            path = Path(row.get("path", ""))
            grouped[label].append(str(path if path.is_absolute() else base / path))
    return grouped


def image_stats(image: np.ndarray) -> dict:
    """shape, dtype, min/max/mean piksel — angka yang sama dicetak di webcam."""
    return {
        "shape": image.shape,
        "dtype": image.dtype,
        "min": int(image.min()),
        "max": int(image.max()),
        "mean": float(image.mean()),
    }


def format_stats(stats: dict) -> str:
    return (f"shape={stats['shape']} dtype={stats['dtype']} "
            f"min={stats['min']} max={stats['max']} mean={stats['mean']:.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="artifacts/models")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug-dir", default=str(DEBUG_DIR))
    args = parser.parse_args(argv)

    model_dir = resolve_model_dir(args.model_dir)
    if model_dir is None:
        print("Model .joblib belum ada di artifacts/models. Jalankan `make train`.")
        return 2
    predictor = SignLanguagePredictor(model_dir / "model.joblib")
    print(f"Model   : {model_dir / 'model.joblib'}")

    manifest = resolve_manifest(args.manifest)
    if manifest is None:
        print("Manifest sibi tidak ditemukan. Pakai --manifest <file.csv>.")
        return 2
    print(f"Manifest: {manifest}")
    grouped = manifest_paths(manifest)

    debug_dir = Path(args.debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows, dumped = [], None
    for label in LABELS:
        pool = grouped[label]
        if not pool:
            print(f"  ! label {label}: tidak ada sampel di manifest")
            continue
        picked = rng.sample(pool, min(SAMPLES_PER_LABEL, len(pool)))
        for index, path in enumerate(picked):
            image = cv2.imread(path)
            if image is None:
                print(f"  ! gagal membaca {path}")
                continue
            result = predictor.predict_image(image, top_k=1)
            output = result["preprocessed"]
            # Satu gambar C disimpan sebagai pembanding visual webcam.
            if dumped is None and label == DUMP_SAMPLE and index == 0:
                dumped = output
            rows.append((label, path, image.shape,
                         result["prediction"]["label"],
                         result["prediction"]["score"], output))

    print(f"\n{'':<4}{'Asli':<6}{'Top-1':<8}{'Skor':<8}{'Input BGR':<18}Gambar")
    print("-" * 96)
    for label, path, shape, predicted, score, _ in rows:
        mark = "OK" if predicted == label else "X "
        print(f"{mark:<4}{label:<6}{predicted:<8}{score * 100:>6.1f}%  "
              f"{shape!s:<18}{Path(path).name}")

    if dumped is not None:
        dump_path = debug_dir / DUMP_FILE
        cv2.imwrite(str(dump_path), dumped)
        print(f"\nPraproses sampel {DUMP_SAMPLE} disimpan: {dump_path}")
        print(f"  {format_stats(image_stats(dumped))}")

    print("\nStatistik praproses tiap sampel:")
    for label, _, _, _, _, output in rows:
        print(f"  {label}: {format_stats(image_stats(output))}")

    matched = sum(1 for label, _, _, predicted, _, _ in rows if predicted == label)
    print(f"\nCocok: {matched}/{len(rows)}")
    return 0 if matched == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
