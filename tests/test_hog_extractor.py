import copy

import cv2
import numpy as np
import pytest

import features.hog_extractor as hog_extractor
from features.hog_extractor import extract_features_batch, extract_hog_features
from preprocessing.image_processor import preprocess_image
from utils import load_config

CONFIG = load_config("configs/config.yaml")


def _preprocessed():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    return preprocess_image(img, CONFIG)


def test_feature_length_matches_128x128_default():
    vec = extract_hog_features(_preprocessed(), CONFIG)
    # 16 sel per sisi -> 15 blok per sisi; 15*15 blok * 4 sel * 9 bin = 8100
    assert vec.shape == (8100,)
    assert vec.dtype == np.float32


def test_feature_length_follows_config():
    cfg = copy.deepcopy(CONFIG)
    cfg["hog"]["orientations"] = 12
    assert extract_hog_features(_preprocessed(), cfg).shape == (10800,)


def test_is_deterministic():
    assert np.array_equal(extract_hog_features(_preprocessed(), CONFIG),
                          extract_hog_features(_preprocessed(), CONFIG))


def test_batch_and_cache_hit(tmp_path, monkeypatch):
    paths = []
    for index in range(3):
        path = tmp_path / f"img_{index}.png"
        cv2.imwrite(str(path), np.full((64, 64, 3), 100 + index * 30,
                                       dtype=np.uint8))
        paths.append(str(path))

    cache_path = tmp_path / "cache.npy"
    features = extract_features_batch(paths, CONFIG, cache_path=cache_path)
    assert features.shape == (3, 8100)
    assert cache_path.is_file()

    def _fail(*args, **kwargs):
        raise AssertionError("cache miss: fitur dihitung ulang")

    monkeypatch.setattr(hog_extractor, "extract_hog_features", _fail)
    again = extract_features_batch(paths, CONFIG, cache_path=cache_path)
    assert np.array_equal(features, again)


def test_batch_unreadable_path_raises(tmp_path):
    bad = tmp_path / "rusak.png"
    bad.write_bytes(b"bukan gambar")
    with pytest.raises(ValueError):
        extract_features_batch([str(bad)], CONFIG,
                               cache_path=tmp_path / "cache.npy")
