"""Audit kualitas dan karakteristik dataset SIBI2 (Tahap 2).

Membaca manifests/manifest_sibi2.csv, lalu memeriksa per gambar:
keterbacaan, konsistensi dimensi, brightness, contrast, blur (varian Laplacian),
luas/posisi tangan (masker non-latar), batas gambar, dan near-duplicate
(phash dCT). Juga membuat contact sheet visual per kelas.

Tidak mengubah file sumber apa pun. Threshold bersifat informatif (bukan
penanda "rusak"): semua ambang diturunkan dari distribusi dataset itu sendiri.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def phash(gray: np.ndarray, size: int = 32) -> np.ndarray:
    """Perceptual hash dCT 64-bit; tahan terhadap resize dan kompresi."""
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(resized.astype(np.float32))
    low = dct[:8, :8]
    return (low > np.median(low)).flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def hand_stats(gray: np.ndarray) -> dict:
    """Estimasi area/posisi tangan dengan Otsu pada gambar grayscale.

    Asumsi: latar dominan (monokrom terang) dan tangan lebih gelap.
    """
    _, mask = cv2.threshold(gray, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    area = float(cv2.countNonZero(mask)) / mask.size
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"area_frac": area, "touches_border": False,
                "bbox_w_frac": 0.0, "bbox_h_frac": 0.0,
                "cx_frac": 0.5, "cy_frac": 0.5}
    biggest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(biggest)
    h_img, w_img = gray.shape
    touches = x == 0 or y == 0 or x + w >= w_img or y + h >= h_img
    return {"area_frac": area, "touches_border": bool(touches),
            "bbox_w_frac": w / w_img, "bbox_h_frac": h / h_img,
            "cx_frac": (x + w / 2) / w_img,
            "cy_frac": (y + h / 2) / h_img}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"min": None, "p5": None, "median": None, "p95": None,
                "max": None}
    return {
        "min": round(float(arr.min()), 3),
        "p5": round(float(np.percentile(arr, 5)), 3),
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(arr.max()), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("manifests/manifest_sibi2.csv"))
    parser.add_argument("--report", type=Path,
                        default=Path("artifacts/reports/sibi2_quality.json"))
    parser.add_argument("--csv", type=Path,
                        default=Path("artifacts/reports/sibi2_quality_per_image.csv"))
    parser.add_argument("--sheet", type=Path,
                        default=Path("outputs/debug/sibi2_contact_sheet.png"))
    parser.add_argument("--sheet-samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    with args.manifest.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    per_image: list[dict] = []
    unreadable: list[str] = []
    label_mismatch: list[str] = []
    hashes: dict[str, list[str]] = defaultdict(list)
    phash_store: list[tuple[np.ndarray, str]] = []
    per_class: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list))
    read_ok = 0

    for row in rows:
        path = Path(row["path"])
        label = row["label"]
        rec = {"path": str(path), "label": label,
               "signer_id": row["signer_id"]}

        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            unreadable.append(str(path))
            per_image.append({**rec, "readable": 0})
            continue
        read_ok += 1

        gray = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                if image.ndim == 3 else image)
        rec.update({
            "width": gray.shape[1], "height": gray.shape[0],
            "brightness": float(gray.mean()),
            "contrast_std": float(gray.std()),
            "contrast_range": float(gray.max() - gray.min()),
            "blur_lap_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        })
        rec.update({k: round(v, 4) for k, v in hand_stats(gray).items()})
        rec["readable"] = 1

        stem = path.stem.upper().lstrip("_")
        if stem[:1] != label:
            label_mismatch.append(f"{path} (stem={stem[:1]}, label={label})")

        rec["sha256"] = sha256_of(path)
        hashes[rec["sha256"]].append(str(path))
        ph = phash(gray)
        phash_store.append((ph, str(path)))
        rec["phash"] = "".join("1" if bit else "0" for bit in ph)

        for key in ("brightness", "contrast_std", "blur_lap_var",
                    "area_frac", "bbox_w_frac", "bbox_h_frac",
                    "cx_frac", "cy_frac"):
            per_class[label][key].append(float(rec[key]))
        per_image.append({**rec, "readable": 1})

    # Near-duplicate: phash dCT 64-bit, pasangan dgn hamming distance <= 5.
    # Threshold 5 dipilih karena jarak acak 64-bit berpusat di 32; <=5 jauh
    # di ekor kiri (≈0.002% kebetulan) dan bukan penanda duplikat mutlak.
    near_pairs: list[tuple[str, str, int]] = []
    distance_histogram: dict[int, int] = defaultdict(int)
    for i in range(len(phash_store)):
        for j in range(i + 1, len(phash_store)):
            d = hamming(phash_store[i][0], phash_store[j][0])
            distance_histogram[d] += 1
            if d <= 5:
                near_pairs.append((phash_store[i][1], phash_store[j][1], d))

    exact_dups = {h: p for h, p in hashes.items() if len(p) > 1}
    build_contact_sheet(per_image, args.sheet_samples, rng, args.sheet)

    readable = [r for r in per_image if r.get("readable") == 1]
    per_class_summary = {}
    for label, vals in sorted(per_class.items()):
        per_class_summary[label] = {
            "n": len(vals["brightness"]),
            "brightness": summarize(vals["brightness"]),
            "contrast_std": summarize(vals["contrast_std"]),
            "blur_lap_var": summarize(vals["blur_lap_var"]),
            "hand_area_frac": summarize(vals["area_frac"]),
            "touches_border_count": sum(
                1 for r in readable
                if r["label"] == label and r["touches_border"]),
        }

    report = {
        "manifest": str(args.manifest),
        "rows_total": len(rows),
        "read_ok": read_ok,
        "unreadable": unreadable,
        "label_mismatch": label_mismatch,
        "label_mismatch_count": len(label_mismatch),
        "exact_duplicate_groups": exact_dups,
        "exact_duplicate_extra_files": sum(len(p) - 1
                                           for p in exact_dups.values()),
        "near_duplicate_pairs": [
            {"a": a, "b": b, "hamming": d}
            for a, b, d in near_pairs[:200]],
        "near_duplicate_pair_count": len(near_pairs),
        "near_duplicate_threshold": 5,
        "hamming_distance_histogram": dict(
            sorted(distance_histogram.items())[:40]),
        "per_class_stats": per_class_summary,
        "global_stats": {
            "brightness": summarize([float(r["brightness"]) for r in readable]),
            "contrast_std": summarize([float(r["contrast_std"]) for r in readable]),
            "blur_lap_var": summarize([float(r["blur_lap_var"]) for r in readable]),
            "hand_area_frac": summarize([float(r["area_frac"]) for r in readable]),
            "hand_center_x": summarize([float(r["cx_frac"]) for r in readable]),
            "hand_center_y": summarize([float(r["cy_frac"]) for r in readable]),
        },
        "contact_sheet": str(args.sheet),
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    args.sheet.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    with args.csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_image[0].keys()))
        writer.writeheader()
        writer.writerows(per_image)

    print(json.dumps({
        "rows_total": report["rows_total"],
        "read_ok": report["read_ok"],
        "unreadable": report["unreadable"],
        "label_mismatch_count": report["label_mismatch_count"],
        "exact_duplicate_extra_files": report["exact_duplicate_extra_files"],
        "near_duplicate_pair_count": report["near_duplicate_pair_count"],
        "global_stats": report["global_stats"],
        "report": str(args.report),
        "per_image_csv": str(args.csv),
        "contact_sheet": str(args.sheet),
    }, indent=2, ensure_ascii=False))

    same_class = sum(1 for a, b, _ in near_pairs
                     if Path(a).parent == Path(b).parent)
    print(f"near_duplicate_same_class={same_class} "
          f"cross_class={len(near_pairs) - same_class}")
    print("hamming_histogram_0_12=" + json.dumps(
        {k: distance_histogram[k] for k in sorted(distance_histogram)[:13]}))
    return 0


def build_contact_sheet(per_image: list[dict], samples_per_class: int,
                        rng: np.random.Generator, out_path: Path) -> None:
    """Grid 6 kolom x 24 baris: satu kelas per baris, sampel acak per kelas.

    Tanpa matplotlib: susun langsung pakai OpenCV (lebih cepat dan ringan).
    """
    labels = sorted({r["label"] for r in per_image if r.get("readable")})
    by_label: dict[str, list[dict]] = defaultdict(list)
    for rec in per_image:
        if rec.get("readable"):
            by_label[rec["label"]].append(rec)

    cell = 128          # ukuran tiap ubin gambar
    label_w = 48        # kolom label huruf di kiri
    pad = 2
    n_rows = len(labels)
    n_cols = samples_per_class
    canvas = np.full((n_rows * (cell + pad) + pad,
                      label_w + n_cols * (cell + pad) + pad, 3),
                     255, dtype=np.uint8)

    for row, label in enumerate(labels):
        pool = by_label[label]
        picks = rng.choice(len(pool), size=min(samples_per_class, len(pool)),
                           replace=False)
        y0 = pad + row * (cell + pad)
        cv2.putText(canvas, label, (4, y0 + cell // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2,
                    cv2.LINE_AA)
        for col, idx in enumerate(picks):
            rec = pool[int(idx)]
            image = cv2.imread(rec["path"])
            tile = cv2.resize(image, (cell, cell),
                              interpolation=cv2.INTER_AREA)
            x0 = label_w + pad + col * (cell + pad)
            canvas[y0:y0 + cell, x0:x0 + cell] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


if __name__ == "__main__":
    raise SystemExit(main())