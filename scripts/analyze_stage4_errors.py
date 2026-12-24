"""Tahap 4E: analisis kesalahan rbf_svm_pca (model terbaik macro F1 S3).

Menggunakan OOF predictions dari stage4. Minimal 6 kesalahan, dengan
confidence, pola antarkelas, dan daftar untuk pemeriksaan manual.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "reports" / "stage4"

oof = json.loads((OUT / "stage4_oof_predictions.json").read_text(encoding="utf-8"))
summary = json.loads((OUT / "stage4_summary.json").read_text(encoding="utf-8"))

BEST = "rbf_svm_pca"
true = oof[f"true_{BEST}"]
pred = oof[f"pred_{BEST}"]
paths = oof["paths"]
groups = oof["groups"]
s3_fold = oof["s3_fold"]

# proba dari summary tidak disimpan; gunakan margin dari probabilitas model
# ulang: gunakan prediksi + label saja untuk analisis; confidence dari
# probabilitas OOF disimpan di stage4_oof_proba.npy jika ada
proba_path = OUT / "stage4_oof_proba.npy"
proba = np.load(proba_path) if proba_path.exists() else None

labels_sorted = sorted(set(true))
idx_true = {l: i for i, l in enumerate(labels_sorted)}

errors = []
for i in range(len(true)):
    if true[i] != pred[i]:
        conf = None
        if proba is not None:
            pi = idx_true.get(pred[i])
            conf = float(proba[i, pi]) if pi is not None else None
        errors.append({
            "image_path": paths[i],
            "image_name": Path(paths[i]).name,
            "group_id": groups[i],
            "s3_fold": s3_fold[i],
            "true": true[i],
            "predicted": pred[i],
            "confidence_pred": round(conf, 4) if conf is not None else None,
        })

print("total errors:", len(errors))
print("error rate:", round(len(errors) / len(true), 4))

# pola antarkelas
pair_counts = Counter((e["true"], e["predicted"]) for e in errors)
print("top confusion pairs (true -> pred):")
for (t, p), c in pair_counts.most_common(15):
    print(f"  {t} -> {p}: {c}")

# per kelas: recall kelas
per_class = {}
for lab in labels_sorted:
    n_true = sum(1 for i in range(len(true)) if true[i] == lab)
    n_correct = sum(1 for i in range(len(true))
                    if true[i] == lab and pred[i] == lab)
    per_class[lab] = {"n_true": n_true, "n_correct": n_correct,
                      "recall": round(n_correct / n_true, 4) if n_true else None}

worst = sorted(per_class.items(), key=lambda kv: kv[1]["recall"])[:8]
print("worst classes by recall:")
for lab, s in worst:
    print(f"  {lab}: recall={s['recall']} ({s['n_correct']}/{s['n_true']})")

# simpan: semua error + top 15 paling sering + worst classes
report = {
    "model": BEST,
    "scenario": "S3 conservative StratifiedGroupKFold seed 42",
    "n_errors": len(errors),
    "n_total": len(true),
    "error_rate": round(len(errors) / len(true), 4),
    "confusion_pairs_top15": [
        {"true": t, "predicted": p, "count": c}
        for (t, p), c in pair_counts.most_common(15)
    ],
    "worst_classes_by_recall": [
        {"label": lab, "recall": s["recall"], "n_correct": s["n_correct"],
         "n_true": s["n_true"]} for lab, s in worst
    ],
    "errors": errors,
}
(OUT / "stage4_error_analysis.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

print("saved:", OUT / "stage4_error_analysis.json")
print("sample errors (first 10):")
for e in errors[:10]:
    print(f"  {e['image_name']}: true={e['true']} pred={e['predicted']} "
          f"conf={e['confidence_pred']} group={e['group_id']}")
