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


def auto_crop_hand(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Best-effort HSV skin crop; returns full image and false on low confidence."""
    if img.ndim == 2:
        return img, False
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 20, 50], dtype=np.uint8)
    upper = np.array([25, 180, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, False
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    image_area = float(img.shape[0] * img.shape[1])
    if area < image_area * 0.01:
        return img, False
    x, y, w, h = cv2.boundingRect(contour)
    pad_x = max(int(w * 0.12), 4)
    pad_y = max(int(h * 0.12), 4)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img.shape[1], x + w + pad_x)
    y2 = min(img.shape[0], y + h + pad_y)
    if (x2 - x1) * (y2 - y1) < image_area * 0.01:
        return img, False
    return img[y1:y2, x1:x2], True
