"""Simulasi pembagian fold dataset SIBI2 (Tahap 2.2).

Membandingkan 3 skenario tanpa training:
  1. StratifiedKFold, 5 fold, shuffle, seed 42.
  2. StratifiedGroupKFold dengan grup = pasangan temporal duplicate terkonfirmasi.
  3. StratifiedGroupKFold dengan grup = temporal + pasangan similar terverifikasi
     kuantitatif (index berdekatan, mask IoU >=0.88, mean pixel diff <=6).

Tidak mengubah gambar, label, manifest, model, atau konfigurasi apa pun.
sklearn tidak dapat diimpor di environment ini (DLL policy), jadi
stratified/grouped kfold ditulis manual dengan numpy.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

N_SPLITS = 5
SEED = 42


def load_manifest(manifest: Path) -> tuple[list[str], np.ndarray]:
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    paths = [r["path"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    return paths, labels


def file_idx(path: str) -> int:
    return int(re.search(r"_(\d+)\.jpg$", path).group(1))


def handmask(path: str) -> np.ndarray:
    bgr = cv2.imread(path)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    bg = cv2.inRange(hsv, (35, 60, 40), (85, 255, 255))
    fg = cv2.bitwise_not(bg)
    return cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = cv2.countNonZero(cv2.bitwise_and(a, b))
    union = cv2.countNonZero(cv2.bitwise_or(a, b))
    return inter / union if union else 0.0


def pixel_diff(p1: str, p2: str) -> float:
    a = cv2.imread(p1).astype(int)
    b = cv2.imread(p2).astype(int)
    return float(np.abs(a - b).mean())


def temporal_groups(paths: list[str]) -> list[set[str]]:
    """22 pasangan d=0 kelas sama -> connected components."""
    rows = list(csv.DictReader(
        Path("artifacts/reports/sibi2_neardup_phash_original.csv")
        .open(encoding="utf-8")))
    d0 = [r for r in rows if r["same_class"] == "True"
          and int(r["hamming_distance"]) == 0]
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in d0:
        ra, rb = find(r["image_path_1"]), find(r["image_path_2"])
        if ra != rb:
            parent[ra] = rb
    groups: dict[str, set[str]] = defaultdict(set)
    for n in parent:
        groups[find(n)].add(n)
    return sorted(groups.values(), key=len, reverse=True)


def verified_similar_pairs(paths: list[str], labels: np.ndarray
                           ) -> list[tuple[str, str, float]]:
    """Pasangan consecutive-index (<=5) dalam kelas sama yang lolos
    IoU mask >=0.88 dan mean pixel diff <=6 (bukti kuantitatif)."""
    by_class: dict[str, list[str]] = defaultdict(list)
    for p, l in zip(paths, labels.tolist()):
        by_class[l].append(p)
    out = []
    for cls, fs in by_class.items():
        fs = sorted(fs, key=file_idx)
        for i in range(len(fs) - 1):
            a, b = fs[i], fs[i + 1]
            if file_idx(b) - file_idx(a) > 5:
                continue
            iou = mask_iou(handmask(a), handmask(b))
            if iou < 0.88:
                continue
            if pixel_diff(a, b) <= 6:
                out.append((a, b, iou))
    return out


def group_ids(paths: list[str], groups: list[set[str]]) -> np.ndarray:
    """Setiap grup dapat satu id; gambar di luar grup dapat id unik."""
    g = np.zeros(len(paths), dtype=int)
    nxt = 0
    for i, p in enumerate(paths):
        for k, members in enumerate(groups):
            if p in members:
                g[i] = k + 1
                break
        else:
            nxt += 1
            g[i] = 100000 + nxt
    return g


def stratified_kfold(y: np.ndarray, n_splits: int = N_SPLITS,
                     seed: int = SEED) -> list[np.ndarray]:
    """StratifiedKFold manual: acak per kelas lalu round-robin ke fold."""
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for c in sorted(set(y.tolist())):
        idx = list(np.where(y == c)[0])
        rng.shuffle(idx)
        for i, ix in enumerate(idx):
            folds[i % n_splits].append(ix)
    return [np.array(sorted(f)) for f in folds]


def stratified_group_kfold(y: np.ndarray, g: np.ndarray,
                           n_splits: int = N_SPLITS,
                           seed: int = SEED) -> list[np.ndarray]:
    """Greedy: kelompok besar dulu, taruh di fold dengan defisit kelas
    terbesar (agar distribusi label fold seimbang)."""
    rng = np.random.default_rng(seed)
    members: dict[int, list[int]] = defaultdict(list)
    for i, gi in enumerate(g.tolist()):
        members[gi].append(i)
    order = list(members.values())
    rng.shuffle(order)
    order.sort(key=len, reverse=True)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    class_totals = {c: int((y == c).sum()) for c in set(y.tolist())}
    fold_class = [{c: 0 for c in class_totals} for _ in range(n_splits)]
    target = {c: total / n_splits for c, total in class_totals.items()}
    for mem in order:
        best, best_score = 0, -1e18
        for k in range(n_splits):
            deficit = sum(target[c] - fold_class[k][c]
                          for c in set(y[mem].tolist()))
            score = deficit - 0.001 * len(folds[k])
            if score > best_score:
                best, best_score = k, score
        folds[best].extend(mem)
        for c in y[mem].tolist():
            fold_class[best][c] += 1
    return [np.array(sorted(f)) for f in folds]


def split_report(name: str, folds: list[np.ndarray], paths: list[str],
                 labels: np.ndarray, g: np.ndarray,
                 pairs: list[dict]) -> dict:
    idx_of = {p: i for i, p in enumerate(paths)}
    classes = sorted(set(labels.tolist()))
    folds_summary = []
    leak_instances = 0
    for k, va in enumerate(folds):
        va_set = set(va.tolist())
        tr = np.array([i for i in range(len(paths)) if i not in va_set])
        counts = {c: int((labels[va] == c).sum()) for c in classes}
        train_missing = [c for c in classes
                         if int((labels[tr] == c).sum()) == 0]
        val_groups = set(g[va].tolist())
        train_groups = set(g[tr].tolist())
        leaked = val_groups & train_groups
        fold_pairs = []
        for r in pairs:
            a, b = idx_of[r["image_path_1"]], idx_of[r["image_path_2"]]
            if (a in va_set) != (b in va_set):
                fold_pairs.append(r)
        leak_instances += len(fold_pairs)
        folds_summary.append({
            "fold": k + 1,
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "class_counts_val": counts,
            "val_min_class": min(counts.values()),
            "val_max_class": max(counts.values()),
            "train_missing_classes": train_missing,
            "leaked_groups": len(leaked),
            "pairs_split_train_val": len(fold_pairs),
            "same_class_pairs_split": sum(
                1 for p in fold_pairs if p["same_class"] == "True"),
            "cross_class_pairs_split": sum(
                1 for p in fold_pairs if p["same_class"] == "False"),
            "d0_pairs_split": sum(
                1 for p in fold_pairs if int(p["hamming_distance"]) == 0),
        })
    ever_split = set()
    for va in folds:
        va_set = set(va.tolist())
        for r in pairs:
            a, b = idx_of[r["image_path_1"]], idx_of[r["image_path_2"]]
            if (a in va_set) != (b in va_set):
                ever_split.add((r["image_path_1"], r["image_path_2"]))
    return {
        "name": name,
        "folds": folds_summary,
        "total_pairs_ever_split": len(ever_split),
        "total_pair_fold_leak_instances": leak_instances,
        "any_missing_class_in_train": any(
            f["train_missing_classes"] for f in folds_summary),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("manifests/manifest_sibi2.csv"))
    parser.add_argument("--report", type=Path,
                        default=Path("artifacts/reports/sibili2_fold_simulation.json"))
    parser.add_argument("--csv", type=Path,
                        default=Path("artifacts/reports/sibili2_fold_assignments.csv"))
    args = parser.parse_args()

    paths, labels = load_manifest(args.manifest)
    classes = sorted(set(labels.tolist()))
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_idx[l] for l in labels])
    pairs = list(csv.DictReader(
        Path("artifacts/reports/sibi2_neardup_phash_original.csv")
        .open(encoding="utf-8")))

    t_groups = temporal_groups(paths)
    sim_pairs = verified_similar_pairs(paths, labels)

    f1 = stratified_kfold(y)
    g2 = group_ids(paths, t_groups)
    f2 = stratified_group_kfold(y, g2)

    # S3: merge temporal groups + verified similar pairs (union-find style)
    merged: list[set[str]] = [set(g) for g in t_groups]
    for a, b, _ in sim_pairs:
        hit = [m for m in merged if a in m or b in m]
        if hit:
            base = hit[0]
            base.update((a, b))
            for other in hit[1:]:
                base |= other
                merged.remove(other)
        else:
            merged.append({a, b})
    merged = [m for m in merged if len(m) >= 2]
    g3 = group_ids(paths, merged)
    f3 = stratified_group_kfold(y, g3)

    reports = [
        split_report("S1_stratified_kfold", f1, paths, labels, g2, pairs),
        split_report("S2_stratified_group_temporal", f2, paths, labels, g2, pairs),
        split_report("S3_stratified_group_temporal_verified", f3, paths, labels, g3, pairs),
    ]

    out = {
        "manifest": str(args.manifest),
        "n_images": len(paths),
        "n_classes": len(classes),
        "seed": SEED,
        "n_splits": N_SPLITS,
        "temporal_groups": {
            "count": len(t_groups),
            "size_histogram": {str(s): sum(1 for g in t_groups if len(g) == s)
                               for s in sorted({len(g) for g in t_groups})},
            "images": sum(len(g) for g in t_groups),
        },
        "verified_similar_pairs": len(sim_pairs),
        "s3_groups_total": len(merged),
        "s3_images_in_groups": sum(len(m) for m in merged),
        "scope_note": "sklearn tidak dapat diimpor di environment ini; "
                      "stratified/grouped kfold diimplementasikan manual.",
        "scenarios": reports,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(out, indent=2, ensure_ascii=False),
                           encoding="utf-8")

    with args.csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_path", "label", "fold_S1", "fold_S2", "fold_S3"])
        fold_of = []
        for folds in (f1, f2, f3):
            m = {}
            for k, va in enumerate(folds):
                for i in va.tolist():
                    m[i] = k + 1
            fold_of.append(m)
        for i, p in enumerate(paths):
            writer.writerow([p, labels[i], fold_of[0][i], fold_of[1][i],
                             fold_of[2][i]])

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
