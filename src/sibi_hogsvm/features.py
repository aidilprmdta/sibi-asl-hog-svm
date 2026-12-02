"""HOG feature extraction."""
from __future__ import annotations

import numpy as np
from skimage.feature import hog

from .config import HogConfig


def extract_hog(gray: np.ndarray, cfg: HogConfig) -> np.ndarray:
    """Compute HOG feature vector (float32)."""
    return hog(
        gray,
        orientations=cfg.orientations,
        pixels_per_cell=tuple(cfg.pixels_per_cell),
        cells_per_block=tuple(cfg.cells_per_block),
        block_norm=cfg.block_norm,
        transform_sqrt=cfg.transform_sqrt,
        feature_vector=True,
    ).astype(np.float32)
