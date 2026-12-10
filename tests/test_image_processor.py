import copy

import cv2
import numpy as np
import pytest

from preprocessing.image_processor import preprocess_image
from utils import load_config

CONFIG = load_config("configs/config.yaml")


def _sample_bgr():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(80, 60, 3), dtype=np.uint8)


def test_bgr_output_shape_range_and_dtype():
    out = preprocess_image(_sample_bgr(), CONFIG)
    assert out.shape == (128, 128)
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_gray_and_bgr_inputs_match():
    img = _sample_bgr()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert np.array_equal(preprocess_image(img, CONFIG),
                          preprocess_image(gray, CONFIG))


def test_is_deterministic():
    assert np.array_equal(preprocess_image(_sample_bgr(), CONFIG),
                          preprocess_image(_sample_bgr(), CONFIG))


def test_skin_seg_changes_result_and_falls_back_when_no_skin():
    cfg = copy.deepcopy(CONFIG)
    cfg["preprocessing"]["use_hsv_skin_seg"] = True
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    img[30:70, 30:70] = (140, 180, 230)  # BGR warna kulit

    with_seg = preprocess_image(img, cfg)
    without_seg = preprocess_image(img, CONFIG)
    assert not np.allclose(with_seg, without_seg)

    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    assert np.array_equal(preprocess_image(blank, cfg),
                          preprocess_image(blank, CONFIG))


def test_histeq_option_differs_from_minmax():
    cfg = copy.deepcopy(CONFIG)
    cfg["preprocessing"]["normalization"] = "histeq"
    low_contrast = np.full((64, 64, 3), 120, dtype=np.uint8)
    low_contrast += np.random.default_rng(1).integers(0, 10, size=(64, 64, 3),
                                                      dtype=np.uint8)
    minmax = preprocess_image(low_contrast, CONFIG)
    histeq = preprocess_image(low_contrast, cfg)
    assert not np.allclose(minmax, histeq)
    assert histeq.min() >= 0.0 and histeq.max() <= 1.0


def test_none_raises():
    with pytest.raises(ValueError):
        preprocess_image(None, CONFIG)
