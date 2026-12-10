"""Praproses gambar bersama untuk training dan inferensi real-time."""
from __future__ import annotations

import cv2
import numpy as np

# Fallback: bila mask kulit mencakup <1% piksel, anggap tidak ada tangan
# dan pakai gambar asli (selaras ambang auto_crop_hand di package lama).
MIN_SKIN_FRACTION = 0.01


def preprocess_image(image: np.ndarray, config: dict) -> np.ndarray:
    """Pipeline deterministik: skin seg (opsional) -> grayscale -> resize -> normalisasi.

    Menerima gambar BGR (cv2.imread / frame webcam), grayscale 2D, BGRA, atau
    (H, W, 1). Mengembalikan float32 2D bernilai 0.0-1.0 dengan ukuran
    ``config["preprocessing"]["img_size"]`` (lebar, tinggi).
    """
    if image is None:
        raise ValueError("Gambar tidak boleh None")
    settings = config["preprocessing"]
    img = image
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if settings.get("use_hsv_skin_seg", False) and img.ndim == 3:
        img = _apply_skin_mask(img, settings)
    if img.ndim == 3:
        img = (img[:, :, 0] if img.shape[2] == 1
               else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    width, height = int(settings["img_size"][0]), int(settings["img_size"][1])
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return _normalize(img, settings.get("normalization", "minmax"))


def _apply_skin_mask(img: np.ndarray, settings: dict) -> np.ndarray:
    """Pertahankan piksel dalam rentang HSV kulit; fallback ke gambar asli."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.asarray(settings["hsv_lower"], dtype=np.uint8)
    upper = np.asarray(settings["hsv_upper"], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    if cv2.countNonZero(mask) < mask.size * MIN_SKIN_FRACTION:
        return img
    return cv2.bitwise_and(img, img, mask=mask)


def _normalize(img: np.ndarray, mode: str) -> np.ndarray:
    """Normalisasi intensitas: 'minmax' skala 0-1, 'histeq' equalize lalu 0-1."""
    if mode == "histeq":
        img = cv2.equalizeHist(img)
    return img.astype(np.float32) / 255.0
