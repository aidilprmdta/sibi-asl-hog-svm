r"""Demo klasifikasi HOG-SVM untuk satu gambar dataset SIBI, tanpa training.

Dipakai bila `make train` tidak bisa jalan di mesin ini (mis. Smart App Control
memblokir scikit-learn). SVM memakai C/gamma tengah dari grid default; hasilnya
sanity check pipeline (preprocess -> HOG -> SVM), bukan skor final.

    python scripts\demo_one.py A
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sibi_hogsvm.config import Config
from sibi_hogsvm.features import extract_hog
from sibi_hogsvm.inference import SignLanguagePredictor
from sibi_hogsvm.preprocess import preprocess_image

SIBI_ROOT = Path(
    r"C:\Users\ASUS\.cache\kagglehub\datasets\alvinbintang\sibi-dataset"
    r"\versions\1\SIBI"
)
DEMO_MODEL = Path("artifacts/models/demo-hogsvm")
PER_CLASS = 100


def load_features(folder: Path, cfg: Config, limit: int) -> np.ndarray:
    """HOG untuk maksimal ``limit`` gambar pertama di folder."""
    vectors = []
    for path in sorted(folder.glob("*"))[:limit]:
        image = cv2.imread(str(path))
        if image is not None:
            vectors.append(extract_hog(
                preprocess_image(image, cfg.preprocess), cfg.hog))
    return np.asarray(vectors, dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args(argv)

    cfg = Config.from_yaml(args.config)
    query = min((SIBI_ROOT / args.label).glob("*"))
    print(f"Gambar uji : {query}")
    label_path = DEMO_MODEL / "model.joblib"

    if not label_path.is_file():
        # Model demo: 24 kelas x 100 gambar, gambar uji dikeluarkan dari latih.
        X, y = [], []
        for label in cfg.labels:
            features = load_features(SIBI_ROOT / label, cfg, PER_CLASS)
            X.append(features)
            y += [label] * len(features)
        X = np.asarray(np.vstack(X))
        y = np.asarray(y)
        held_out = np.zeros(len(y), dtype=bool)
        held_out[::PER_CLASS] = True  # baris pertama tiap blok kelas
        print(f"Latih demo : {int((~held_out).sum())} sampel, "
              f"{X.shape[1]} fitur HOG")
        model = SVC(C=16.0, gamma="scale", probability=True,
                    random_state=cfg.seed).fit(X[~held_out], y[~held_out])
        label_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, label_path)
        (DEMO_MODEL / "config.json").write_text(
            json.dumps({"config": cfg.model_dump()}), encoding="utf-8")

    predictor = SignLanguagePredictor(label_path, cfg.labels)
    result = predictor.predict_image(cv2.imread(str(query)), top_k=3)
    print(f"Prediksi   : {result['prediction']['label']} "
          f"({result['prediction']['score'] * 100:.1f}%)")
    print("Top-3      : " + ", ".join(
        f"{item['label']} {item['score'] * 100:.1f}%"
        for item in result["top_k"]))
    return 0 if result["prediction"]["label"] == args.label else 1


if __name__ == "__main__":
    raise SystemExit(main())
