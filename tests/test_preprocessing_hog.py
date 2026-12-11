"""Skenario H-01..H-05: praproses bersama + HOG deterministik."""
import cv2
import numpy as np
import pytest

from sibi_hogsvm.config import Config, HogConfig, PreprocessConfig
from sibi_hogsvm.features import extract_hog, extract_hog_batch
from sibi_hogsvm.preprocess import _resize_interpolation, preprocess_image

CFG = Config()
SKIN_BGR = (140, 180, 230)


# H-01: menerima grayscale/BGR/BGRA, menolak dtype dan kanal tak didukung.
@pytest.mark.parametrize(
    "shape",
    [(64, 64), (64, 64, 1), (80, 60, 3), (60, 80, 4)],
)
def test_h01_accepts_supported_shapes(shape):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    out = preprocess_image(img, CFG.preprocess)
    assert out.shape == (64, 64)
    assert out.dtype == np.uint8


@pytest.mark.parametrize(
    "img",
    [
        np.zeros((32, 32), dtype=np.float32),
        np.zeros((32, 32, 2), dtype=np.uint8),
    ],
)
def test_h01_rejects_unsupported_input(img):
    with pytest.raises(ValueError):
        preprocess_image(img, CFG.preprocess)


# H-02: kanal alpha digabung ke latar putih sebelum konversi warna.
def test_h02_alpha_composited_on_white():
    cfg = PreprocessConfig(pad_to_square=False)
    transparent = np.zeros((16, 16, 4), dtype=np.uint8)
    transparent[..., 3] = 0
    assert cv2.minMaxLoc(preprocess_image(transparent, cfg))[1] == 255

    opaque = np.zeros((16, 16, 4), dtype=np.uint8)
    opaque[..., 3] = 255
    assert preprocess_image(opaque, cfg).max() == 0

    half = np.zeros((16, 16, 4), dtype=np.uint8)
    half[..., 3] = 128
    assert preprocess_image(half, cfg).mean() == pytest.approx(127, abs=1)


# H-03: masking kulit HSV hanya untuk input berwarna; gray tidak dikonversi.
def test_h03_skin_mask_keeps_skin_and_blanks_background():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :32] = SKIN_BGR
    img[:, 32:] = (255, 0, 0)
    cfg = PreprocessConfig(pad_to_square=False, use_hsv_skin=True)
    out = preprocess_image(img, cfg)
    assert out[:, :20].mean() > 100
    assert out[:, 44:].max() == 0


def test_h03_gray_input_is_not_reconverted():
    gray = np.tile(np.linspace(10, 200, 64, dtype=np.uint8), (64, 1))
    with_skin = PreprocessConfig(use_hsv_skin=True)
    without_skin = PreprocessConfig(use_hsv_skin=False)
    assert np.array_equal(
        preprocess_image(gray, with_skin),
        preprocess_image(gray, without_skin),
    )


# H-04: padding persegi menjaga rasio aspek (tanpa padding terjadi distorsi).
def test_h04_pad_to_square_preserves_aspect_ratio():
    img = np.full((100, 200), 255, dtype=np.uint8)
    img[30:70, 80:120] = 0

    def aspect_ratio(out):
        ys, xs = np.nonzero(out < 128)
        return (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)

    padded = preprocess_image(img, PreprocessConfig(pad_to_square=True))
    distorted = preprocess_image(img, PreprocessConfig(pad_to_square=False))
    assert padded.shape == distorted.shape == (64, 64)
    assert 0.8 <= aspect_ratio(padded) <= 1.25
    assert 0.35 <= aspect_ratio(distorted) <= 0.65


# H-05: INTER_LINEAR saat memperbesar citra kecil, INTER_AREA saat mengecilkan.
def test_h05_interpolation_follows_scale_direction():
    assert _resize_interpolation((8, 8), 64) == cv2.INTER_LINEAR
    assert _resize_interpolation((100, 200), 64) == cv2.INTER_AREA
    tiny = np.full((8, 8), 90, dtype=np.uint8)
    out = preprocess_image(tiny, CFG.preprocess)
    assert out.shape == (64, 64)
    assert out.dtype == np.uint8


def test_h06_constant_image_yields_zero_vector():
    cfg = CFG.hog
    vec = extract_hog(np.full((64, 64), 128, dtype=np.uint8), cfg)
    assert vec.shape == (1764,)
    assert np.count_nonzero(vec) == 0


def test_h07_default_64_has_1764_features():
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    vec = extract_hog(gray, CFG.hog)
    assert vec.shape == (1764,)
    assert vec.dtype == np.float32


def test_h08_128_input_has_8100_features():
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    vec = extract_hog(gray, CFG.hog)
    assert vec.shape == (8100,)
    assert vec.dtype == np.float32


def test_h09_batch_matches_single_and_uses_cache(tmp_path):
    rng = np.random.default_rng(0)
    images = [
        rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        for _ in range(3)
    ]
    batch = extract_hog_batch(images, CFG.hog)
    assert batch.shape == (3, 1764)
    assert batch.dtype == np.float32
    for index, image in enumerate(images):
        assert np.array_equal(batch[index], extract_hog(image, CFG.hog))

    cache_path = tmp_path / "hog" / "batch.npy"
    first = extract_hog_batch(images, CFG.hog, cache=cache_path)
    assert cache_path.is_file()
    second = extract_hog_batch(images, CFG.hog, cache=cache_path)
    assert np.array_equal(first, second)

    with pytest.raises(ValueError, match="cache"):
        extract_hog_batch(images[:2], CFG.hog, cache=cache_path)
    with pytest.raises(ValueError, match="kosong"):
        extract_hog_batch([], CFG.hog)


def test_h10_config_parameters_change_descriptor():
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    assert extract_hog(gray, HogConfig(orientations=12)).shape == (2352,)
    assert extract_hog(gray, HogConfig(pixels_per_cell=[16, 16])).shape == (
        324,
    )
    plain = extract_hog(gray, CFG.hog)
    sqrted = extract_hog(gray, HogConfig(transform_sqrt=True))
    assert sqrted.shape == plain.shape
    assert not np.array_equal(plain, sqrted)

