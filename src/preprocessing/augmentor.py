"""Augmentasi citra offline/on-the-fly untuk data latih (Bheda & Radpour).

Transformasi ringan yang menjaga makna semantik isyarat: rotasi kecil,
translasi maksimal 10% dimensi gambar, kecerahan/kontras ringan, dan flip
horizontal opsional (mengubah tangan kanan menjadi tangan kiri; default mati).

Aturan pakai: augmentasi HANYA untuk data latih. Data validasi/uji selalu
memakai fitur asli dari ``extract_features_batch``.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import cv2
import numpy as np

from features.hog_extractor import extract_features_batch, extract_hog_features
from models.svm_trainer import DEFAULT_MODEL_DIR, train_svm
from preprocessing.image_processor import preprocess_image

DEFAULT_SETTINGS = {
    "enabled": True,
    "copies": 2,
    "max_rotation_deg": 10.0,
    "max_translation_pct": 0.10,
    "brightness_delta": 20,
    "contrast_range": (0.9, 1.1),
    "horizontal_flip": False,
}
FLIP_WARNING = (
    "horizontal_flip aktif: citra dicerminkan sehingga tangan kanan tampak "
    "seperti tangan kiri. Pastikan distribusi data uji mendukung hal ini."
)


def _settings(config: dict) -> dict:
    merged = dict(DEFAULT_SETTINGS)
    merged.update(config.get("augmentation", {}))
    return merged


def augment_image(image: np.ndarray, seed: int, config: dict) -> np.ndarray:
    """Rotasi + translasi + kecerahan/kontras (+ flip opsional) yang deterministik."""
    settings = _settings(config)
    rng = np.random.default_rng(seed)
    if settings["horizontal_flip"] and rng.random() < 0.5:
        image = cv2.flip(image, 1)

    height, width = image.shape[:2]
    max_deg = float(settings["max_rotation_deg"])
    max_shift_pct = float(settings["max_translation_pct"])
    angle = float(rng.uniform(-max_deg, max_deg))
    dx = float(rng.uniform(-max_shift_pct, max_shift_pct) * width)
    dy = float(rng.uniform(-max_shift_pct, max_shift_pct) * height)

    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    matrix[0, 2] += dx
    matrix[1, 2] += dy
    warped = cv2.warpAffine(image, matrix, (width, height),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)

    low, high = settings["contrast_range"]
    alpha = float(rng.uniform(float(low), float(high)))
    delta = float(settings["brightness_delta"])
    beta = float(rng.uniform(-delta, delta))
    return cv2.convertScaleAbs(warped, alpha=alpha, beta=beta)


def build_train_features(train_df, config: dict) -> tuple:
    """Fitur HOG data latih + salinan augmentasi. HANYA untuk split latih.

    Mengembalikan (X, y, groups). Baris dasar tanpa augmentasi berada di awal
    (diambil dari cache ``extract_features_batch``), diikuti ``copies`` salinan
    per gambar dengan seed deterministik (seed + index*1000 + copy).
    """
    paths = train_df["filepath"].tolist()
    X_base = extract_features_batch(paths, config)
    y_base = train_df["label"].to_numpy()
    groups_base = (train_df["signer_id"].to_numpy()
                   if "signer_id" in train_df.columns else None)

    settings = _settings(config)
    copies = int(settings["copies"]) if settings["enabled"] else 0
    if copies <= 0:
        return X_base, y_base, groups_base
    if settings["horizontal_flip"]:
        warnings.warn(FLIP_WARNING, UserWarning, stacklevel=2)

    seed = int(config.get("seed", 42))
    extra_X = []
    for index, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Gambar tidak dapat dibaca: {path}")
        for copy_index in range(copies):
            augmented = augment_image(
                image, seed + index * 1000 + copy_index, config)
            extra_X.append(extract_hog_features(
                preprocess_image(augmented, config), config))

    X = np.concatenate([X_base, np.asarray(extra_X, dtype=np.float32)])
    y = np.concatenate([y_base, np.repeat(y_base, copies)])
    groups = (np.concatenate([groups_base, np.repeat(groups_base, copies)])
              if groups_base is not None else None)
    return X, y, groups


def train_augmented_svm(train_df, config: dict,
                        model_dir: str | Path = DEFAULT_MODEL_DIR) -> dict:
    """Latih SVM: grid search di fitur asli, refit di fitur ber-augmentasi.

    Salinan augmentasi tidak masuk ke GridSearchCV sehingga skor CV tidak
    terkontaminasi duplikat gambar; validasi/uji tetap memakai fitur asli.
    """
    X_aug, y_aug, groups = build_train_features(train_df, config)
    n_base = len(train_df)
    has_augmentation = len(X_aug) > n_base
    return train_svm(
        X_aug[:n_base], y_aug[:n_base], config,
        signer_ids=groups[:n_base] if groups is not None else None,
        model_dir=model_dir,
        X_refit=X_aug if has_augmentation else None,
        y_refit=y_aug if has_augmentation else None,
    )


def export_augmented(df, config: dict, out_dir: str | Path,
                     copies: int | None = None) -> Path:
    """Offline: tulis salinan augmentasi ke disk untuk inspeksi/laporan."""
    out = Path(out_dir)
    settings = _settings(config)
    n_copies = int(settings["copies"]) if copies is None else copies
    if settings["horizontal_flip"]:
        warnings.warn(FLIP_WARNING, UserWarning, stacklevel=2)

    seed = int(config.get("seed", 42))
    written = 0
    for index, (path, label) in enumerate(
            zip(df["filepath"].tolist(), df["label"].tolist())):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Gambar tidak dapat dibaca: {path}")
        for copy_index in range(n_copies):
            augmented = augment_image(
                image, seed + index * 1000 + copy_index, config)
            target = (out / f"copy_{copy_index}" / str(label)
                      / f"{Path(path).stem}_{copy_index}.png")
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), augmented)
            written += 1
    print(f"Tersimpan {written} gambar augmentasi di {out}")
    return out
