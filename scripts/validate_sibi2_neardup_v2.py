"""Validasi near-duplicate SIBI2 (Tahap 3.3) - hitung ulang penuh dari gambar.

Kandidat: pHash DCT 64-bit (ambang hamming <= 5, sama seperti audit lama).
Tiap kandidat divalidasi dengan bukti kuantitatif tambahan dari gambar asli:
  * mask_iou    : IoU masker tangan (latar hijau dibuang via HSV)
  * pixel_diff  : mean absolute diff grayscale (0..255)
  * file_idx_diff: jarak nomor file dalam kelas (proxy urutan pengambilan)

Ambang (baseline acak 3.000 pasangan: IoU>=0.85 hanya 0,1%, pdiff<=8 0,27%):
  strong_temporal_near_duplicate : same class, didx<=10, IoU>=0.85, pdiff<=8
  candidate_near_duplicate       : same class, didx<=10, IoU>=0.75, pdiff<=10
  similar_structure_not_confirmed: same class lainnya
  cross_class_candidate_requiring_review : beda kelas (priority high bila
                                   IoU>=0.80 dan pdiff<=8)

Tidak mengubah gambar, manifest, label, atau artefak lama.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

MANIFEST = Path("manifests/manifest_sibi2.csv")
REPORT = Path("artifacts/reports/sibi2_neardup_v2.json")
CSV_ALL = Path("artifacts/reports/sibi2_neardup_v2_pairs_all.csv")
CSV_STRONG = Path("artifacts/reports/sibi2_neardup_v2_strong_temporal.csv")
CSV_CROSS = Path("artifacts/reports/sibi2_neardup_v2_cross_class.csv")
SHEET_STRONG = Path("outputs/debug/sibi2_neardup_v2_strong.png")
SHEET_CROSS = Path("outputs/debug/sibi2_neardup_v2_cross.png")

PHASH_THRESHOLD = 5
STRONG_DIDX, STRONG_IOU, STRONG_PDIFF = 10, 0.85, 8.0
CAND_DIDX, CAND_IOU, CAND_PDIFF = 10, 0.75, 10.0
CROSS_IOU, CROSS_PDIFF = 0.80, 8.0
BASELINE_SEED, BASELINE_N = 7, 3000


def file_idx(path: str) -> int:
    return int(re.search(r"_(\d+)\.jpg$", path).group(1))


def phash(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype(np.float32))[:8, :8].flatten()
    return low > np.median(low)


def hand_mask(bgr: np.ndarray) -> np.ndarray:
    """Tangan = bukan latar hijau. HSV karena latar hijau dominan di dataset."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    bg = cv2.inRange(hsv, (35, 60, 40), (85, 255, 255))
    fg = cv2.bitwise_not(bg)
    return cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = cv2.countNonZero(cv2.bitwise_or(a, b))
    if not union:
        return 0.0
    return cv2.countNonZero(cv2.bitwise_and(a, b)) / union


def label_of(path: str) -> str:
    return Path(path).parent.name


def union_groups(pairs: list[dict]) -> list[set[str]]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        ra, rb = find(p["image_path_1"]), find(p["image_path_2"])
        if ra != rb:
            parent[ra] = rb
    groups: dict[str, set] = defaultdict(set)
    for node in parent:
        groups[find(node)].add(node)
    return sorted(groups.values(), key=len, reverse=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    for row in rows[1:]:
        fieldnames += [k for k in row if k not in fieldnames]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_sheet(pairs: list[dict], out_path: Path, title: str,
                tile: int = 112) -> None:
    if not pairs:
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
            text = (f"{Path(pair[key]).name} "
                    f"[{pair['label_1'] if col == 0 else pair['label_2']}] "
                    f"d={pair['hamming']} pd={pair['pixel_diff']:.1f}")
            cv2.putText(canvas, text, (x0, y0 + tile - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1,
                        cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)

def classify(pairs: list[dict]) -> None:
    for p in pairs:
        if not p["same_class"]:
            p["category"] = "cross_class_candidate_requiring_review"
        elif (p["file_idx_diff"] <= STRONG_DIDX
              and p["mask_iou"] >= STRONG_IOU
              and p["pixel_diff"] <= STRONG_PDIFF):
            p["category"] = "strong_temporal_near_duplicate"
        elif (p["file_idx_diff"] <= CAND_DIDX
              and p["mask_iou"] >= CAND_IOU
              and p["pixel_diff"] <= CAND_PDIFF):
            p["category"] = "candidate_near_duplicate"
        else:
            p["category"] = "similar_structure_not_confirmed_duplicate"


def recompute(rows: list[dict]) -> tuple[dict[str, dict], list[list[str]]]:
    data: dict[str, dict] = {}
    hashes: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        bgr = cv2.imread(r["path"])
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        with open(r["path"], "rb") as fh:
            hashes[hashlib.sha256(fh.read()).hexdigest()].append(r["path"])
        data[r["path"]] = {
            "label": r["label"], "idx": file_idx(r["path"]),
            "gray": gray, "mask": hand_mask(bgr), "phash": phash(gray),
        }
    return data, [sorted(v) for v in hashes.values() if len(v) > 1]


def candidate_pairs(data: dict[str, dict]) -> list[dict]:
    out = []
    for a, b in combinations(data, 2):
        da, db = data[a], data[b]
        d = int(np.count_nonzero(da["phash"] != db["phash"]))
        if d > PHASH_THRESHOLD:
            continue
        out.append({
            "image_path_1": a, "label_1": da["label"],
            "image_path_2": b, "label_2": db["label"],
            "same_class": da["label"] == db["label"], "hamming": d,
            "file_idx_diff": abs(da["idx"] - db["idx"]),
            "mask_iou": round(iou(da["mask"], db["mask"]), 4),
            "pixel_diff": round(float(np.abs(
                da["gray"].astype(np.int16)
                - db["gray"].astype(np.int16)).mean()), 3),
            "category": "",
        })
    classify(out)
    return out


def baseline(data: dict[str, dict], paths: list[str]) -> dict:
    rng = np.random.default_rng(BASELINE_SEED)
    ious, diffs = [], []
    for _ in range(BASELINE_N):
        a, b = rng.choice(len(paths), size=2, replace=False)
        pa, pb = data[paths[int(a)]], data[paths[int(b)]]
        ious.append(iou(pa["mask"], pb["mask"]))
        diffs.append(float(np.abs(pa["gray"].astype(np.int16)
                                  - pb["gray"].astype(np.int16)).mean()))
    return {
        "n_samples": BASELINE_N, "seed": BASELINE_SEED,
        "iou_median": round(float(np.median(ious)), 3),
        "iou_p95": round(float(np.percentile(ious, 95)), 3),
        "pdiff_median": round(float(np.median(diffs)), 2),
        "pdiff_p95": round(float(np.percentile(diffs, 95)), 2),
        "frac_iou_ge_0.85": round(float(np.mean(np.array(ious) >= 0.85)), 5),
        "frac_pdiff_le_8": round(float(np.mean(np.array(diffs) <= 8)), 5),
    }


def export_artifacts(data: dict[str, dict], pairs: list[dict],
                     exact_groups: list[list[str]]) -> dict:
    strong = [p for p in pairs
              if p["category"] == "strong_temporal_near_duplicate"]
    cross = [p for p in pairs if p["category"].startswith("cross_class")]
    for p in cross:
        p["review_priority"] = (
            "high" if (p["mask_iou"] >= CROSS_IOU
                       and p["pixel_diff"] <= CROSS_PDIFF) else "low")
    groups = union_groups(strong)
    group_rows = [{
        "group_id": f"ST{k:02d}", "size": len(g),
        "labels": ";".join(sorted({label_of(p) for p in g})),
        "members": ";".join(Path(p).name for p in
                            sorted(g, key=lambda p: (label_of(p),
                                                     file_idx(p)))),
    } for k, g in enumerate(groups, 1)]
    write_csv(CSV_ALL, pairs)
    write_csv(CSV_STRONG, strong)
    write_csv(CSV_CROSS, sorted(
        cross, key=lambda p: (p["review_priority"] != "high",
                              p["pixel_diff"])))
    build_sheet(strong[:60], SHEET_STRONG,
                f"Strong temporal near-duplicate (n={len(strong)}, "
                f"{len(groups)} grup; tampil 60)")
    high = [p for p in cross if p["review_priority"] == "high"]
    build_sheet(high, SHEET_CROSS,
                f"Cross-class prioritas tinggi (n={len(high)})")
    return {"strong": strong, "cross": cross, "groups": groups,
            "group_rows": group_rows}




def main() -> int:
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    data, exact_groups = recompute(rows)
    pairs = candidate_pairs(data)
    out = export_artifacts(data, pairs, exact_groups)
    strong, cross, groups = out["strong"], out["cross"], out["groups"]

    dist = Counter(p["hamming"] for p in pairs)
    report = {
        "stage": "3.3",
        "manifest": str(MANIFEST),
        "n_images": len(data),
        "n_classes": len({v["label"] for v in data.values()}),
        "recomputed_from_raw_images": True,
        "exact_duplicate_groups": len(exact_groups),
        "candidate_pairs": {
            "phash_method": "DCT 64-bit, low 8x8, median threshold (DC ikut)",
            "threshold_hamming": PHASH_THRESHOLD,
            "total_pairs": len(pairs),
            "hamming_histogram": {str(k): dist[k] for k in sorted(dist)},
            "same_class_pairs": sum(1 for p in pairs if p["same_class"]),
            "cross_class_pairs": len(cross),
            "d0_same_class": sum(1 for p in pairs
                                 if p["same_class"] and p["hamming"] == 0),
            "d0_cross_class": sum(1 for p in pairs
                                  if not p["same_class"] and p["hamming"] == 0),
        },
        "validation": {
            "mask": "HSV hijau-latar (35,60,40)-(85,255,255) dibuang, "
                    "morph open 7x7 -> masker tangan",
            "strong": {"file_idx_diff<=": STRONG_DIDX,
                       "mask_iou>=": STRONG_IOU,
                       "pixel_diff<=": STRONG_PDIFF},
            "candidate": {"file_idx_diff<=": CAND_DIDX,
                          "mask_iou>=": CAND_IOU,
                          "pixel_diff<=": CAND_PDIFF},
            "cross_priority_high": {"mask_iou>=": CROSS_IOU,
                                    "pixel_diff<=": CROSS_PDIFF},
            "random_baseline": baseline(data, list(data)),
        },
        "category_counts": dict(Counter(p["category"] for p in pairs)),
        "cross_class_review_priority": dict(Counter(
            p["review_priority"] for p in cross)),
        "strong_temporal_groups": {
            "pair_count": len(strong),
            "group_count": len(groups),
            "images_in_groups": sum(len(g) for g in groups),
            "size_histogram": dict(sorted(Counter(
                len(g) for g in groups).items())),
            "groups": out["group_rows"],
        },
        "visual_check": "Tidak ada verifikasi visual manual oleh agen. "
                        "Contact sheet tersedia untuk pemeriksaan manusia.",
        "limitations": [
            ("Jarak nomor file hanya proxy urutan pengambilan; waktu asli "
             "tidak ada di manifest."),
            ("Masker tangan berbasis warna latar hijau; lengan/bayangan "
             "dapat menurunkan IoU."),
            ("pHash menangkap frekuensi rendah, kemiripan latar ikut "
             "memengaruhi hash."),
            "Keputusan relabel/grup akhir tetap butuh tinjauan manusia.",
        ],
        "artifacts": {
            "report": str(REPORT), "pairs_all": str(CSV_ALL),
            "strong_temporal": str(CSV_STRONG),
            "cross_class": str(CSV_CROSS),
            "sheet_strong": str(SHEET_STRONG),
            "sheet_cross": str(SHEET_CROSS),
        },
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                      encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "candidate_pairs", "category_counts", "cross_class_review_priority")},
        indent=2, ensure_ascii=False))
    print("strong groups", len(groups),
          "images", report["strong_temporal_groups"]["images_in_groups"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
