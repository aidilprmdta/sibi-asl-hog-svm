import cv2
import numpy as np

from sibi_hogsvm.augmentation import augment_image
from sibi_hogsvm.cli import _training_data
from sibi_hogsvm.config import Config


def test_augment_is_deterministic_and_preserves_shape():
    image = np.full((64, 64, 3), 180, dtype=np.uint8)
    cv2.circle(image, (32, 32), 12, (30, 30, 30), -1)
    first = augment_image(image, seed=42)
    second = augment_image(image, seed=42)
    assert first.shape == image.shape
    assert np.array_equal(first, second)


def test_augmentation_is_created_only_for_training_indices(tmp_path):
    image_path = tmp_path / "sample.png"
    cv2.imwrite(
        str(image_path),
        np.pad(
            np.full((20, 20, 3), 255, dtype=np.uint8),
            ((22, 22), (22, 22), (0, 0)),
        ),
    )
    cfg = Config()
    cfg.augmentation.enabled = True
    cfg.augmentation.copies = 1
    rows = [{"path": str(image_path)}]
    X = np.zeros((1, 1764), dtype=np.float32)
    y = np.asarray(["A"])
    groups = np.asarray(["signer_1"])

    augmented_X, augmented_y, augmented_groups = _training_data(
        rows, cfg, X, y, groups, np.asarray([0])
    )
    assert augmented_X.shape == (2, 1764)
    assert augmented_y.tolist() == ["A", "A"]
    assert augmented_groups.tolist() == ["signer_1", "signer_1"]
