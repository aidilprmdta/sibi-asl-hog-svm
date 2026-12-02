import numpy as np
import pytest

from sibi_hogsvm.config import Config
from sibi_hogsvm.features import extract_hog
from sibi_hogsvm.preprocess import to_gray_square


def test_config_loads_default_yaml():
    cfg = Config.from_yaml("configs/default.yaml")
    assert cfg.preprocess.size == 64
    assert cfg.hog.orientations == 9
    assert len(cfg.labels) == 24


@pytest.mark.parametrize("shape", [
    (64, 64),                     # gray
    (80, 60, 3),                  # BGR
    (60, 80, 4),                  # BGRA
])
def test_to_gray_square_returns_size(shape):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    out = to_gray_square(img, 64)
    assert out.shape == (64, 64)
    assert out.dtype == np.uint8


def test_hog_vector_length_default():
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    cfg = Config()
    vec = extract_hog(gray, cfg.hog)
    assert vec.shape == (1764,)
    assert vec.dtype == np.float32


def test_hog_deterministic():
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    cfg = Config()
    assert np.array_equal(extract_hog(gray, cfg.hog),
                          extract_hog(gray, cfg.hog))
