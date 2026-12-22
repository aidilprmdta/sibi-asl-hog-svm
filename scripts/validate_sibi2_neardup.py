"""Validasi near-duplicate dataset SIBI2 (Tahap 3).

Membandingkan tiga hash dan membuat bukti visual:
  1. phash_original   : persis seperti di audit_sibi2_quality.py (DC ikut median).
  2. phash_corrected  : low-pass 8x8, DC dikeluarkan dari median (standar pHash).
  3. fg_phash         : pHash pada crop tangan (foreground Otsu).

Tidak mengubah gambar/manifest/label. Semua ambang bersifat informatif.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np


def gray_of(image: np.ndarray) -> np.ndarray:
    return (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3 else image)


def phash_original(gray: np.ndarray, size: int = 32) -> np.ndarray:
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    low = cv2.dct(resized.astype(np.float32))[:8, :8]
    return (low > np.median(low)).flatten()


def phash_corrected(gray: np.ndarray, size: int = 32) -> np.ndarray:
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    low = cv2.dct(resized.astype(np.float32))[:8, :8]
    ac = low.flatten()[1:]                    # buang DC
    return (ac > np.median(ac))


def foreground_phash(gray: np.ndarray, size: int = 32) -> np.ndarray:
    """pHash terkoreksi yang hanya melihat crop bounding box tangan (Otsu)."""
    _, mask = cv2.threshold(gray, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return phash_corrected(gray, size)
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    low = cv2.dct(resized.astype(np.float32))[:8, :8]
    ac = low.flatten()[1:]
    return (ac > np.median(ac))


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def load_records(manifest: Path) -> list[dict]:
    with manifest.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    records = []
    for row in rows:
        path = Path(row["path"])
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            continue
        gray = gray_of(image)
        records.append({
            "path": str(path),
            "label": row["label"],
            "phash_original": phash_original(gray),
            "phash_corrected": phash_corrected(gray),
            "fg_phash": foreground_phash(gray),
        })
    return records


def pair_rows(records: list[dict], key: str, threshold: int) -> list[dict]:
    out = []
    for a, b in combinations(records, 2):
        d = hamming(a[key], b[key])
        if d <= threshold:
            out.append({
                "image_path_1": a["path"],
                "label_1": a["label"],
                "image_path_2": b["path"],
                "label_2": b["label"],
                "hamming_distance": d,
                "same_class": a["label"] == b["label"],
            })
    return out


def distribution(pairs: list[dict]) -> dict:
    buckets = {0: 0, 1: 0, 2: 0}
    for p in pairs:
        d = p["hamming_distance"]
        buckets[0 if d == 0 else (1 if d <= 2 else 2)] += 1
    same = sum(1 for p in pairs if p["same_class"])
    unique = {p["image_path_1"] for p in pairs} | {p["image_path_2"]
                                                   for p in pairs}
    return {
        "total_pairs": len(pairs),
        "distance_0": buckets[0],
        "distance_1_2": buckets[1],
        "distance_3_5": buckets[2],
        "same_class_pairs": same,
        "cross_class_pairs": len(pairs) - same,
        "unique_images_involved": len(unique),
        "same_class_distance_0": sum(
            1 for p in pairs if p["same_class"]
            and p["hamming_distance"] == 0),
        "cross_class_distance_0": sum(
            1 for p in pairs if not p["same_class"]
            and p["hamming_distance"] == 0),
    }


def build_pair_sheet(pairs: list[dict], out_path: Path, title: str,
                     tile: int = 112) -> None:
    """Grid: tiap baris satu pasangan (kiri | kanan) dengan teks label/jarak."""
    if not pairs:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return
    gap, header, row_h = 2, 28, 114
    canvas = np.full((header + len(pairs) * row_h + gap,
                      2 * tile + gap * 3, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, title, (4, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 0, 0), 1, cv2.LINE_AA)
    for row, pair in enumerate(pairs):
        y0 = header + row * row_h
        for col, key in enumerate(("image_path_1", "image_path_2")):
            image = cv2.imread(pair[key])
            image = cv2.resize(image, (tile, tile),
                               interpolation=cv2.INTER_AREA)
            x0 = gap + col * (tile + gap)
            canvas[y0:y0 + tile, x0:x0 + tile] = image
            label = pair["label_1" if col == 0 else "label_2"]
            text = f"{Path(pair[key]).name} [{label}] d={pair['hamming_distance']}"
            cv2.putText(canvas, text, (x0, y0 + tile - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 1,
                        cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def build_group_sheet(group: list[str], out_path: Path, title: str,
                      tile: int = 112) -> None:
    """Grid 6 kolom untuk satu kelompok near-duplicate."""
    if not group:
        return
    cols = 6
    rows = (len(group) + cols - 1) // cols
    gap = 2
    canvas = np.full((rows * (tile + gap) + gap,
                      cols * (tile + gap) + gap, 3), 245, dtype=np.uint8)
    for i, path in enumerate(group):
        image = cv2.imread(path)
        image = cv2.resize(image, (tile, tile),
                           interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        y0, x0 = gap + r * (tile + gap), gap + c * (tile + gap)
        canvas[y0:y0 + tile, x0:x0 + tile] = image
        cv2.putText(canvas, f"{Path(path).parent.name}/{Path(path).name}",
                    (x0, y0 + tile - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (0, 0, 0), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def connected_groups(pairs: list[dict]) -> list[set]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in pairs:
        ra, rb = find(pair["image_path_1"]), find(pair["image_path_2"])
        if ra != rb:
            parent[ra] = rb
    groups: dict[str, set] = defaultdict(set)
    for node in parent:
        groups[find(node)].add(node)
    return sorted(groups.values(), key=len, reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("manifests/manifest_sibi2.csv"))
    parser.add_argument("--report", type=Path,
                        default=Path("artifacts/reports/sibi2_neardup.json"))
    parser.add_argument("--csv-dir", type=Path,
                        default=Path("artifacts/reports"))
    parser.add_argument("--sheet-dir", type=Path,
                        default=Path("outputs/debug"))
    parser.add_argument("--threshold", type=int, default=5)
    parser.add_argument("--fg-threshold", type=int, default=5)
    parser.add_argument("--same-class-sample", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_records(args.manifest)
    rng = np.random.default_rng(args.seed)
    args.csv_dir.mkdir(parents=True, exist_ok=True)
    args.sheet_dir.mkdir(parents=True, exist_ok=True)

    methods = {}
    for key, threshold in (("phash_original", args.threshold),
                           ("phash_corrected", args.threshold),
                           ("fg_phash", args.fg_threshold)):
        pairs = pair_rows(records, key, threshold)
        csv_path = args.csv_dir / f"sibi2_neardup_{key}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(pairs[0].keys()))
            writer.writeheader()
            writer.writerows(pairs)
        dist = distribution(pairs)
        dist["csv"] = str(csv_path)
        methods[key] = {"pairs": pairs, "distribution": dist}

    orig = methods["phash_original"]["pairs"]
    zero = [p for p in orig if p["hamming_distance"] == 0]
    cross = [p for p in orig if not p["same_class"]]
    same_1_5 = [p for p in orig if p["same_class"]
                and 1 <= p["hamming_distance"] <= 5]
    sample_n = min(args.same_class_sample, len(same_1_5))
    idx = (rng.choice(len(same_1_5), size=sample_n, replace=False)
           if same_1_5 else [])
    same_sample = [same_1_5[int(i)] for i in idx]

    sheets = {
        "zero_distance": args.sheet_dir / "sibi2_neardup_zero.png",
        "cross_class": args.sheet_dir / "sibi2_neardup_cross_class.png",
        "same_class_sample": args.sheet_dir / "sibi2_neardup_same_class.png",
    }
    build_pair_sheet(zero, sheets["zero_distance"],
                     f"Pasangan hamming=0 (n={len(zero)})")
    build_pair_sheet(cross, sheets["cross_class"],
                     f"Pasangan lintas kelas d<=5 (n={len(cross)})")
    build_pair_sheet(same_sample, sheets["same_class_sample"],
                     f"Sampel kelas sama d=1..5 (n={len(same_sample)}"
                     f" dari {len(same_1_5)})")

    report = {
        "manifest": str(args.manifest),
        "n_images": len(records),
        "threshold": args.threshold,
        "fg_threshold": args.fg_threshold,
        "methods": {k: v["distribution"] for k, v in methods.items()},
        "sheets": {k: str(v) for k, v in sheets.items()},
    }
    groups = connected_groups(orig)
    group_sizes = defaultdict(int)
    for g in groups:
        group_sizes[len(g)] += 1
    report["connected_groups"] = {
        "count": len(groups),
        "size_histogram": dict(sorted(group_sizes.items())),
        "images_in_groups_of_2plus": sum(len(g) for g in groups
                                         if len(g) >= 2),
        "largest_group": {
            "size": len(groups[0]),
            "labels": dict(sorted(
                Counter(Path(p).parent.name for p in groups[0]).items())),
        } if groups else None,
    }
    build_group_sheet(
        sorted(groups[0]) if groups else [],
        args.sheet_dir / "sibi2_neardup_largest_group.png",
        f"Kelompok terbesar (n={len(groups[0]) if groups else 0})")
    report["sheets"]["largest_group"] = str(
        args.sheet_dir / "sibi2_neardup_largest_group.png")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(json.dumps(report["methods"], indent=2, ensure_ascii=False))
    print(json.dumps({"sheets": report["sheets"],
                      "report": str(args.report)}, indent=2,
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())