"""Tes integritas pipeline sebelum eksperimen penuh dijalankan."""
import copy

import cv2
import numpy as np

from features.hog_extractor import extract_hog_features
from preprocessing.augmentor import build_train_features
from preprocessing.dataset_loader import (CLASS_TO_INDEX, STATIC_CLASSES,
                                          load_dataset)
from preprocessing.image_processor import preprocess_image
from utils import load_config

CONFIG = load_config("configs/config.yaml")


def _write_image(path, size=48, level=120):
    image = np.full((size, size, 3), level, dtype=np.uint8)
    image[size // 4:size // 2, size // 4:size // 2] = 220
    cv2.imwrite(str(path), image)


def _make_dataset(root, spec):
    """spec: daftar (label, signer, jumlah) -> satu folder per penutur."""
    for label, signer, count in spec:
        folder = root / signer
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            _write_image(folder / f"{label}_{signer}_{index}.png")


def test_loso_folds_have_disjoint_signers(tmp_path):
    root = tmp_path / "dataset"
    _make_dataset(root, [("A", "signer_1", 2), ("B", "signer_1", 2),
                         ("A", "signer_2", 2), ("B", "signer_2", 2),
                         ("A", "signer_3", 2), ("B", "signer_3", 2)])
    df = load_dataset(root, "synthetic")
    signers = sorted(df["signer_id"].unique())
    assert len(signers) == 3

    config = copy.deepcopy(CONFIG)
    config["augmentation"].update({"enabled": True, "copies": 1})

    for held_out in signers:
        train_df = df[df["signer_id"] != held_out]
        test_df = df[df["signer_id"] == held_out]
        train_signers = set(train_df["signer_id"])
        test_signers = set(test_df["signer_id"])

        # 1) anti-leakage penutur: tidak ada penutur uji di fold latih
        assert set(train_signers).isdisjoint(set(test_signers))
        assert not set(train_df["filepath"]) & set(test_df["filepath"])
        assert len(train_df) + len(test_df) == len(df)

        # 2) augmentasi tetap tidak boleh memasukkan penutur uji
        X, y, groups = build_train_features(train_df, config)
        assert len(X) == len(train_df) * 2
        assert set(map(str, groups)) <= set(map(str, train_signers))
        assert set(map(str, groups)).isdisjoint({held_out})


def test_file_and_webcam_frame_produce_identical_features(tmp_path):
    path = tmp_path / "A_signer_1_0.png"
    _write_image(path)
    from_file = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    webcam_frame = np.ascontiguousarray(from_file)  # frame kamera = array BGR

    processed_file = preprocess_image(from_file, CONFIG)
    processed_frame = preprocess_image(webcam_frame, CONFIG)
    assert processed_file.shape == (128, 128)
    assert processed_file.dtype == np.float32
    assert processed_file.min() >= 0.0 and processed_file.max() <= 1.0
    assert np.array_equal(processed_file, processed_frame)

    features_file = extract_hog_features(processed_file, CONFIG)
    features_frame = extract_hog_features(processed_frame, CONFIG)
    assert features_file.shape == (8100,)
    assert np.isfinite(features_file).all()
    assert np.array_equal(features_file, features_frame)

    # frame kamera grayscale (1-channel) harus konsisten dengan BGR
    gray = cv2.cvtColor(from_file, cv2.COLOR_BGR2GRAY)
    assert np.array_equal(preprocess_image(gray, CONFIG), processed_file)
    assert np.array_equal(
        extract_hog_features(preprocess_image(gray, CONFIG), CONFIG),
        features_file)


def test_only_24_static_classes_enter_feature_matrix(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    for label, count in (("A", 2), ("J", 2), ("Y", 2), ("Z", 2)):
        for index in range(count):
            _write_image(root / f"{label}_s1_{index}.png")

    df = load_dataset(root, "synthetic")
    assert set(df["label"]) == {"A", "Y"}
    assert "J" not in set(df["label"]) and "Z" not in set(df["label"])
    for row in df.itertuples():
        assert row.label_idx == CLASS_TO_INDEX[row.label]

    config = copy.deepcopy(CONFIG)
    config["augmentation"].update({"enabled": True, "copies": 1})
    X, y, _ = build_train_features(df, config)
    labels = set(map(str, y))
    assert labels <= set(STATIC_CLASSES)
    assert "J" not in labels and "Z" not in labels
    assert len(X) == len(df) * 2


def test_class_index_order_is_deterministic():
    assert len(STATIC_CLASSES) == 24
    assert "J" not in STATIC_CLASSES and "Z" not in STATIC_CLASSES
    assert [CLASS_TO_INDEX[label] for label in STATIC_CLASSES] == list(range(24))
    assert CLASS_TO_INDEX["A"] == 0
    assert CLASS_TO_INDEX["Y"] == 23
    # kontrak urutan kelas antara config.yaml dan loader dataset
    assert CONFIG["classes"] == STATIC_CLASSES
