"""Deteksi tangan MediaPipe Hands sebagai auto-cropper untuk demo live."""
from __future__ import annotations

import cv2

HAND_PADDING = 0.20
INSTALL_HINT = (
    "MediaPipe tidak terpasang. Jalankan: "
    'python -m pip install -e ".[live]"'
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


class MediaPipeHandDetector:
    """Bungkus mediapipe.solutions.hands; kembalikan bbox tangan per frame."""

    def __init__(self, max_num_hands: int = 1,
                 min_detection_confidence: float = 0.6,
                 padding: float = HAND_PADDING) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:  # pragma: no cover - butuh wheel mediapipe
            raise RuntimeError(INSTALL_HINT) from exc
        self.padding = padding
        self._mp = mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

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

    def close(self) -> None:
        self._hands.close()
