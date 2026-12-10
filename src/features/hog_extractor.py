"""Ekstraksi fitur HOG untuk training dan inferensi real-time."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog
from tqdm import tqdm

from preprocessing.image_processor import preprocess_image

DEFAULT_CACHE_DIR = Path("data/processed")


def extract_hog_features(preprocessed_img: np.ndarray, config: dict,
                         visualize: bool = False):
    """Hitung vektor HOG 1D (float32) dari keluaran preprocess_image.

    Parameter dibaca dari ``config["hog"]``; default Dalal & Triggs:
    9 bin 0-180 derajat, sel 8x8, blok 2x2, L2-Hys. Bila ``visualize``,
    kembalikan tuple (fitur, gambar_gradien) untuk keperluan visualisasi.
    """
    settings = config["hog"]
    result = hog(
        preprocessed_img,
        orientations=int(settings["orientations"]),
        pixels_per_cell=tuple(settings["pixels_per_cell"]),
        cells_per_block=tuple(settings["cells_per_block"]),
        block_norm=settings["block_norm"],
        feature_vector=True,
        visualize=visualize,
    )
    if visualize:
        features, hog_image = result
        return features.astype(np.float32), hog_image
    return result.astype(np.float32)


def extract_features_batch(image_paths, config: dict,
                           cache_path: str | Path | None = None) -> np.ndarray:
    """Ekstraksi HOG untuk banyak gambar dengan progress bar tqdm dan cache .npy.

    Baris ke-i hasil sesuai dengan ``image_paths`` ke-i. Cache divalidasi dari
    daftar path plus hash config (preprocessing + hog); isi gambar yang berubah
    tanpa mengubah path tidak membatalkan cache, hapus file cache untuk rebuild.
    """
    paths = [str(path) for path in image_paths]
    if cache_path is None:
        cache_path = DEFAULT_CACHE_DIR / f"hog_features_{_config_hash(config)}.npy"
    cache_path = Path(cache_path)
    paths_path = cache_path.with_name(cache_path.stem + "_paths.npy")
    if cache_path.is_file() and paths_path.is_file():
        if np.load(paths_path, allow_pickle=False).tolist() == paths:
            return np.load(cache_path, allow_pickle=False)

    features = np.asarray(
        [_extract_from_path(path, config)
         for path in tqdm(paths, desc="Ekstraksi HOG")],
        dtype=np.float32,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, features)
    np.save(paths_path, np.asarray(paths))
    return features


def _extract_from_path(path: str, config: dict) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Gambar tidak dapat dibaca: {path}")
    return extract_hog_features(preprocess_image(image, config), config)


def _config_hash(config: dict) -> str:
    payload = json.dumps(
        {"preprocessing": config["preprocessing"], "hog": config["hog"]},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
