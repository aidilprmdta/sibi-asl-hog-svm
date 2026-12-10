import copy

import cv2
import numpy as np
import pandas as pd
import pytest

from features.hog_extractor import extract_features_batch
from models.svm_trainer import train_svm
from preprocessing.augmentor import (augment_image, build_train_features,
                                     export_augmented, train_augmented_svm)
from utils import load_config

CONFIG = load_config("configs/config.yaml")


def _make_df(tmp_path, spec):
    """spec: daftar (label, signer, jumlah_gambar)."""
    rows = []
    for label, signer, count in spec:
        for i in range(count):
            image = np.full((48, 48, 3), 60, dtype=np.uint8)
            image[8:20, 8:30 + i] = 220
            path = tmp_path / f"{label}_{signer}_{i}.png"
            cv2.imwrite(str(path), image)
            rows.append({"filepath": str(path), "label": label,
                         "signer_id": signer})
    return pd.DataFrame(rows)


def test_augment_preserves_shape_for_gray_and_color():
    config = copy.deepcopy(CONFIG)
    color = np.full((48, 48, 3), 100, dtype=np.uint8)
    gray = np.full((48, 48), 100, dtype=np.uint8)
    assert augment_image(color, 0, config).shape == color.shape
    assert augment_image(gray, 0, config).shape == gray.shape
    assert augment_image(gray, 0, config).dtype == np.uint8


def test_augment_is_deterministic_and_seed_sensitive():
    config = copy.deepcopy(CONFIG)
    image = np.full((48, 48, 3), 120, dtype=np.uint8)
    image[10:20, 10:25] = 240
    assert np.array_equal(augment_image(image, 7, config),
                          augment_image(image, 7, config))
    assert not np.array_equal(augment_image(image, 7, config),
                              augment_image(image, 8, config))


def test_flip_flag_controls_mirroring():
    neutral = copy.deepcopy(CONFIG)
    neutral["augmentation"].update({
        "max_rotation_deg": 0.0, "max_translation_pct": 0.0,
        "brightness_delta": 0, "contrast_range": [1.0, 1.0],
        "horizontal_flip": False,
    })
    image = np.full((48, 48, 3), 40, dtype=np.uint8)
    image[8:32, 8:20] = 230

    never = [augment_image(image, seed, neutral) for seed in range(20)]
    assert all(np.allclose(out, image, atol=1) for out in never)

    flipped_cfg = copy.deepcopy(neutral)
    flipped_cfg["augmentation"]["horizontal_flip"] = True
    outputs = [augment_image(image, seed, flipped_cfg) for seed in range(20)]
    n_flipped = sum(np.allclose(out, cv2.flip(image, 1), atol=1)
                    for out in outputs)
    assert 0 < n_flipped < 20


def test_build_train_features_augments_train_rows_only(tmp_path):
    df = _make_df(tmp_path, [("A", "signer_0", 2), ("B", "signer_0", 1),
                             ("A", "signer_1", 1)])
    config = copy.deepcopy(CONFIG)
    config["augmentation"].update({"enabled": True, "copies": 2})

    X, y, groups = build_train_features(df, config)
    assert len(X) == len(df) * 3
    assert np.array_equal(X[:len(df)],
                          extract_features_batch(df["filepath"].tolist(),
                                                 config))
    assert y.tolist() == (df["label"].tolist()
                          + np.repeat(df["label"].to_numpy(), 2).tolist())
    assert groups.tolist() == (df["signer_id"].tolist()
                               + np.repeat(df["signer_id"].to_numpy(),
                                           2).tolist())


def test_loso_loop_never_augments_validation_fold(tmp_path):
    df = _make_df(tmp_path, [("A", "signer_0", 2), ("B", "signer_0", 2),
                             ("A", "signer_1", 2), ("B", "signer_1", 2)])
    config = copy.deepcopy(CONFIG)
    config["augmentation"].update({"enabled": True, "copies": 1})

    for signer in ("signer_0", "signer_1"):
        train_fold = df[df["signer_id"] != signer]
        validation_fold = df[df["signer_id"] == signer]
        X_train, _, _ = build_train_features(train_fold, config)
        X_valid = extract_features_batch(
            validation_fold["filepath"].tolist(), config)
        assert len(X_train) == len(train_fold) * 2
        assert len(X_valid) == len(validation_fold)  # tanpa salinan


def test_flip_emits_warning(tmp_path):
    df = _make_df(tmp_path, [("A", "signer_0", 1)])
    config = copy.deepcopy(CONFIG)
    config["augmentation"].update({"enabled": True, "copies": 1,
                                   "horizontal_flip": True})
    with pytest.warns(UserWarning, match="horizontal_flip"):
        build_train_features(df, config)


def test_train_augmented_svm_keeps_cv_score_clean(tmp_path):
    df = _make_df(tmp_path, [("A", "signer_0", 3), ("B", "signer_0", 3),
                             ("A", "signer_1", 3), ("B", "signer_1", 3)])
    config = copy.deepcopy(CONFIG)
    config["svm"].update({"C_grid": [1], "gamma_grid": ["scale"]})
    config["augmentation"].update({"enabled": True, "copies": 1})

    augmented = train_augmented_svm(df, config, model_dir=tmp_path / "aug")
    plain = train_svm(
        extract_features_batch(df["filepath"].tolist(), config),
        df["label"].to_numpy(), config,
        signer_ids=df["signer_id"].to_numpy(),
        model_dir=tmp_path / "plain",
    )

    assert augmented["cv_score"] == plain["cv_score"]
    assert augmented["best_params"] == plain["best_params"]
    assert (tmp_path / "aug" / "svm_model.joblib").is_file()
    assert augmented["model"].predict(extract_features_batch(
        df["filepath"].tolist()[:3], config)).shape == (3,)


def test_export_augmented_writes_copies(tmp_path):
    images_dir = tmp_path / "imgs"
    images_dir.mkdir()
    df = _make_df(images_dir, [("A", "signer_0", 2), ("B", "signer_0", 1)])
    config = copy.deepcopy(CONFIG)
    config["augmentation"].update({"enabled": True, "copies": 2})

    out = export_augmented(df, config, tmp_path / "aug")
    files = list(out.rglob("*.png"))
    assert len(files) == len(df) * 2
    assert all(cv2.imread(str(path)) is not None for path in files)
