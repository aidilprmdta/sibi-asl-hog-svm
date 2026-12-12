"""HOG feature extraction (Dalal & Triggs, 2005)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage.feature import hog

from .config import HogConfig


def extract_hog(gray: np.ndarray, cfg: HogConfig,
               visualize: bool = False):
    """Vektor HOG 1D float32; 64x64 default -> 1764, 128x128 -> 8100.

    Bila ``visualize``, kembalikan tuple ``(fitur, gambar_gradien)`` untuk
    inspeksi mode debug; jalur audio/klasifikasi tetap memakai vektor saja.
    """
    result = hog(
        gray,
        orientations=cfg.orientations,
        pixels_per_cell=tuple(cfg.pixels_per_cell),
        cells_per_block=tuple(cfg.cells_per_block),
        block_norm=cfg.block_norm,
        transform_sqrt=cfg.transform_sqrt,
        feature_vector=True,
        visualize=visualize,
    )
    if visualize:
        features, hog_image = result
        return features.astype(np.float32), hog_image
    return result.astype(np.float32)


def extract_hog_batch(
    images: list[np.ndarray],
    cfg: HogConfig,
    cache: str | Path | None = None,
) -> np.ndarray:
    """Vektor HOG untuk banyak citra, dengan cache .npy opsional.

    shortcut: cache tidak memeriksa isi citra maupun konfigurasi, jadi pakai
    nama berkas per dataset+konfigurasi (lihat scripts/cache_hog_features.py).
    """
    if not images:
        raise ValueError("daftar gambar kosong")
    cache_path = Path(cache) if cache is not None else None
    if cache_path is not None and cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        if cached.ndim != 2 or cached.shape[0] != len(images):
            raise ValueError(
                f"cache {cache_path} tidak cocok: bentuk {cached.shape} "
                f"untuk {len(images)} gambar"
            )
        return cached.astype(np.float32, copy=False)

    features = np.asarray(
        [extract_hog(image, cfg) for image in images], dtype=np.float32
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, features)
    return features

