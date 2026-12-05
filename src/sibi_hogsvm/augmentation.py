"""Deterministic augmentation for HOG-SVM experiments."""
from __future__ import annotations

import cv2
import numpy as np


def augment_image(
    image: np.ndarray,
    seed: int,
    max_rotation_deg: float = 8.0,
    max_translation_px: int = 3,
    horizontal_flip: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if horizontal_flip and rng.random() < 0.5:
        image = cv2.flip(image, 1)
    height, width = image.shape[:2]
    angle = float(rng.uniform(-max_rotation_deg, max_rotation_deg))
    dx = int(rng.integers(-max_translation_px, max_translation_px + 1))
    dy = int(rng.integers(-max_translation_px, max_translation_px + 1))

    matrix = cv2.getRotationMatrix2D(
        (width / 2.0, height / 2.0), angle, 1.0
    )
    matrix[0, 2] += dx
    matrix[1, 2] += dy
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
