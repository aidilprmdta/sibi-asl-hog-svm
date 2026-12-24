"""Simpan OOF proba rbf_svm_pca untuk analisis kesalahan."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sibi_hogsvm.config import Config

SEED = 42
OUT = ROOT / "artifacts" / "reports" / "stage4"

cfg = Config.from_yaml("configs/default.yaml")
CLASSES = np.array(cfg.labels)
X = np.load(ROOT / "data/processed/hog_features/hog_64_890252690d82_X.npy")
y_cache = np.load(ROOT / "data/processed/hog_features/hog_64_890252690d82_y.npy")
folds = json.loads((ROOT / "artifacts/reports/sibi2_stage35_fold_assignments.json")
                   .read_text(encoding="utf-8"))
assign = folds["assignments"]
labels = np.array([a["label"] for a in assign])
s3_folds = np.array([a["s3_fold"] for a in assign])

oof_proba = np.full((len(labels), len(CLASSES)), np.nan)
for fold in range(5):
    va = s3_folds == fold
    tr = ~va
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=SEED)),
        ("clf", SVC(kernel="rbf", C=1.0, gamma="scale",
                    class_weight="balanced", probability=True,
                    random_state=SEED)),
    ])
    model.fit(X[tr], labels[tr])
    proba = model.predict_proba(X[va])
    for j, c in enumerate(model.classes_):
        k = int(np.where(CLASSES == c)[0][0])
        oof_proba[va, k] = proba[:, j]
    print(f"fold {fold} done", flush=True)

assert not np.isnan(oof_proba).any()
np.save(OUT / "stage4_oof_proba.npy", oof_proba.astype(np.float32))
print("saved:", OUT / "stage4_oof_proba.npy", oof_proba.shape)
