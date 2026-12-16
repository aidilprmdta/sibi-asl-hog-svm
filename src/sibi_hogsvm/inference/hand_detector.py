"""Deteksi tangan MediaPipe Hands sebagai auto-cropper untuk demo live."""
from __future__ import annotations

import cv2
import numpy as np

HAND_PADDING = 0.20
INSTALL_HINT = (
    "MediaPipe tidak terpasang. Jalankan: "
    'python -m pip install -e ".[live]"'
)
SOLUTIONS_HINT = (
    "MediaPipe terpasang tanpa API `solutions` (butuh 0.10.x dengan "
    "`mp.solutions.hands` dan `mp.solutions.selfie_segmentation`). "
    'Jalankan: python -m pip install "mediapipe==0.10.21"'
)


def landmarks_to_box(landmarks, width: int, height: int,
                     padding: float = HAND_PADDING) -> tuple[int, int, int, int]:
    """BBox pixel (x1, y1, x2, y2) dari 21 landmark + margin persentase.

    Margin dihitung dari ukuran tangan itu sendiri agar jari tidak terpotong,
    lalu dipotong ke batas frame.
    """
    xs = [float(point.x) for point in landmarks]
    ys = [float(point.y) for point in landmarks]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    pad_x = (right - left) * padding
    pad_y = (bottom - top) * padding
    x1 = int(max(0.0, (left - pad_x) * width))
    y1 = int(max(0.0, (top - pad_y) * height))
    x2 = int(min(float(width), (right + pad_x) * width))
    y2 = int(min(float(height), (bottom + pad_y) * height))
    if x2 <= x1:
        x1, x2 = max(0, x1 - 1), min(width, x2 + 1)
    if y2 <= y1:
        y1, y2 = max(0, y1 - 1), min(height, y2 + 1)
    return x1, y1, x2, y2


def landmarks_to_square_box(landmarks, width: int, height: int,
                            padding: float = HAND_PADDING
                            ) -> tuple[int, int, int, int]:
    """Kotak persegi 1:1 dari 21 landmark + padding 20% (dipotong ke frame).

    Sisi persegi mengikuti dimensi terpanjang tangan sehingga jari tidak
    terpotong; preproses (`pad_to_square`) kemudian tidak menambah distorsi.
    """
    xs = [float(point.x) for point in landmarks]
    ys = [float(point.y) for point in landmarks]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    span_x = (right - left) * width
    span_y = (bottom - top) * height
    side = max(span_x, span_y) * (1.0 + 2.0 * padding)
    center_x = (left + right) * 0.5 * width
    center_y = (top + bottom) * 0.5 * height
    x1 = round(center_x - side / 2.0)
    y1 = round(center_y - side / 2.0)
    x2 = round(center_x + side / 2.0)
    y2 = round(center_y + side / 2.0)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return landmarks_to_box(landmarks, width, height, padding)
    return x1, y1, x2, y2


def plain_background(frame: np.ndarray, mask, value: int = 0) -> np.ndarray:
    """Ganti piksel latar (mask <= 0.5) dengan warna polos ``value``.

    ``mask`` adalah keluaran selfie_segmentation (float 0..1, HxW). Bila mask
    tidak ada atau ukurannya tidak cocok, frame dikembalikan apa adanya.
    ``value`` None berarti masking dimatikan (mode latar "none").
    """
    if frame is None or mask is None or value is None:
        return frame
    keep = np.asarray(mask, dtype=np.float32) > 0.5
    if keep.shape[:2] != frame.shape[:2]:
        return frame
    out = np.full_like(frame, int(value))
    out[keep] = frame[keep]
    return out


class MediaPipeHandDetector:
    """Bungkus mediapipe.solutions.hands + selfie_segmentation per frame."""

    def __init__(self, max_num_hands: int = 1,
                 min_detection_confidence: float = 0.6,
                 padding: float = HAND_PADDING,
                 segmentation: bool = True,
                 background: int = 0) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:  # pragma: no cover - butuh wheel mediapipe
            raise RuntimeError(INSTALL_HINT) from exc
        solutions = getattr(mp, "solutions", None)
        if solutions is None or not hasattr(solutions, "hands"):
            raise RuntimeError(SOLUTIONS_HINT)
        self.padding = padding
        self.background = int(background)
        self._mp = mp
        self._hands = solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )
        self._segmenter = (
            self._make_segmenter(solutions) if segmentation else None
        )

    @staticmethod
    def _make_segmenter(solutions):
        """SelfieSegmentation opsional; None bila modul tidak tersedia."""
        try:
            return solutions.selfie_segmentation.SelfieSegmentation(
                model_selection=1
            )
        except (AttributeError, RuntimeError):  # pragma: no cover - versi beda
            return None

    def detect(self, frame) -> tuple[int, int, int, int] | None:
        """BBox tangan pertama pada frame BGR, atau None bila tidak ada."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        height, width = frame.shape[:2]
        return landmarks_to_box(
            result.multi_hand_landmarks[0].landmark, width, height, self.padding
        )

    def detect_square(self, frame) -> tuple[int, int, int, int] | None:
        """Kotak persegi 1:1 + padding 20%: ROI yang sama dengan preproses."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        height, width = frame.shape[:2]
        return landmarks_to_square_box(
            result.multi_hand_landmarks[0].landmark, width, height, self.padding
        )

    def segment(self, frame) -> np.ndarray:
        """Salinan frame dengan latar di belakang tangan jadi warna polos."""
        if self._segmenter is None or self.background is None:
            return frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            result = self._segmenter.process(rgb)
        except (RuntimeError, ValueError):  # pragma: no cover - frame aneh
            return frame
        return plain_background(
            frame, getattr(result, "segmentation_mask", None), self.background
        )

    def close(self) -> None:
        self._hands.close()
        if self._segmenter is not None:
            self._segmenter.close()

