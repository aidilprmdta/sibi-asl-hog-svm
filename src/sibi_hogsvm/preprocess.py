"""Image preprocessing: grayscale, pad to square, resize.

Single shared source used by both training and inference.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray_square(img: np.ndarray, size: int) -> np.ndarray:
    """Accept BGR/BGRA/gray (uint8). Return uint8 (size, size)."""
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        rgb = img[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        img = rgb.astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    s = max(h, w)
    top = (s - h) // 2
    left = (s - w) // 2
    img = cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left,
                             cv2.BORDER_REPLICATE)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
