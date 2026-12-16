"""Praproses tunggal untuk training, evaluasi, API, dan demo.

Semua tahap memakai :func:`preprocess_image` yang sama agar fitur HOG selalu
dihitung dari citra dengan perlakuan identik.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import PreprocessConfig

SKIN_LOWER = np.array([0, 20, 50], dtype=np.uint8)
SKIN_UPPER = np.array([25, 180, 255], dtype=np.uint8)
SKIN_KERNEL = np.ones((5, 5), dtype=np.uint8)


def preprocess_image(img: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Ubah citra uint8 menjadi grayscale persegi ``(cfg.size, cfg.size)``.

    Menerima grayscale 2D, BGR 3 kanal, atau BGRA 4 kanal. Kanal alpha
    digabung ke latar putih, masking kulit HSV opsional, padding replikasi
    bila ``pad_to_square``, lalu resize (INTER_LINEAR saat memperbesar citra
    kecil, INTER_AREA saat mengecilkan).
    """
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ValueError("citra harus array numpy uint8")
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    if img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] in (3, 4):
        if img.shape[2] == 4:
            img = _composite_on_white(img)
        mode = cfg.background_mode
        if mode == "none" and cfg.use_hsv_skin:
            mode = "skin_hsv"  # opsi lama tetap berjalan
        if mode == "skin_hsv":
            img = _apply_skin_mask(img, cfg.bg_fill)
        elif mode == "mediapipe_mask":
            # MediaPipe membersihkan latar di pipeline live (sebelum fungsi ini
            # dipanggil); di sini hanya jaga kontrak: gambar sudah bersih.
            pass
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("citra harus grayscale, BGR 3 kanal, atau BGRA 4 kanal")

    if cfg.pad_to_square:
        gray = _pad_square(gray)
    interpolation = _resize_interpolation(gray.shape, cfg.size)
    return cv2.resize(gray, (cfg.size, cfg.size), interpolation=interpolation)


def _composite_on_white(img: np.ndarray) -> np.ndarray:
    """Gabung kanal alpha ke latar putih sebelum konversi warna (H-02)."""
    alpha = img[..., 3:4].astype(np.float32) / 255.0
    color = img[..., :3].astype(np.float32)
    blended = color * alpha + 255.0 * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _apply_skin_mask(img: np.ndarray, fill: int = 0) -> np.ndarray:
    """Pertahankan piksel berkulit di rentang HSV; sisanya jadi warna polos."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, SKIN_LOWER, SKIN_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, SKIN_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, SKIN_KERNEL)
    if fill:
        return cv2.bitwise_or(img, np.full_like(img, int(fill)), mask=~mask)
    return cv2.bitwise_and(img, img, mask=mask)


def _pad_square(img: np.ndarray) -> np.ndarray:
    """Padding replikasi ke persegi agar rasio aspek tidak terdistorsi (H-04)."""
    height, width = img.shape[:2]
    if height == width:
        return img
    side = max(height, width)
    top = (side - height) // 2
    left = (side - width) // 2
    return cv2.copyMakeBorder(
        img,
        top,
        side - height - top,
        left,
        side - width - left,
        cv2.BORDER_REPLICATE,
    )


def _resize_interpolation(shape: tuple[int, ...], size: int) -> int:
    """INTER_LINEAR saat memperbesar (mis. 8x8), INTER_AREA saat mengecilkan."""
    return cv2.INTER_LINEAR if min(shape[:2]) < size else cv2.INTER_AREA


def auto_crop_hand(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Best-effort HSV skin crop; returns full image and false on low confidence."""
    if img.ndim == 2:
        return img, False
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, SKIN_LOWER, SKIN_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, SKIN_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, SKIN_KERNEL)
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

