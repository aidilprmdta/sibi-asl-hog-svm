import copy

import cv2
import numpy as np
import pandas as pd
import pytest

from models.baselines import train_and_eval_knn
from utils import load_config

CONFIG = load_config("configs/config.yaml")
LABEL_IDX = {"A": 0, "B": 1, "C": 2}
BAR_POSITIONS = {"A": (8, 26), "B": (24, 42), "C": (40, 58)}


def _make_split(tmp_path, seed=42):
    rng = np.random.default_rng(seed)
    train_rows, test_rows = [], []
    for label, (top, bottom) in BAR_POSITIONS.items():
        for signer in ("signer_0", "signer_1"):
            for i in range(6):
                image = np.full((64, 64), 30, dtype=np.uint8)
                shift = int(rng.integers(-2, 3))
                image[max(0, top + shift):min(64, bottom + shift), 8:56] = 230
                path = tmp_path / f"{label}_{signer}_{i}.png"
                cv2.imwrite(str(path), image)
                row = {"filepath": str(path), "label": label,
                       "label_idx": LABEL_IDX[label], "signer_id": signer}
                (train_rows if i < 4 else test_rows).append(row)
    return pd.DataFrame(train_rows), pd.DataFrame(test_rows)


def test_knn_uses_given_split_and_tunes_grid(tmp_path):
    train_df, test_df = _make_split(tmp_path)
    result = train_and_eval_knn(train_df, test_df, CONFIG)

    assert result["baseline"] == "hog_knn"
    assert result["best_params"]["knn__n_neighbors"] in [3, 5, 7]
    assert result["best_params"]["knn__metric"] in ["euclidean", "manhattan"]
    assert 0.0 <= result["cv_score"] <= 1.0
    assert result["metrics"]["accuracy"] > 0.8
    assert 0.0 <= result["metrics"]["top3_accuracy"] <= 1.0
    assert result["inference"]["mean_ms"] > 0
    assert result["inference"]["n_frames"] <= 30


def test_knn_is_deterministic(tmp_path):
    train_df, test_df = _make_split(tmp_path)
    first = train_and_eval_knn(train_df, test_df, CONFIG)
    second = train_and_eval_knn(train_df, test_df, CONFIG)
    assert first["best_params"] == second["best_params"]
    assert first["metrics"] == second["metrics"]


def test_cnn_baseline_smoke(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from models.baselines import train_and_eval_cnn

    train_df, test_df = _make_split(tmp_path)
    config = copy.deepcopy(CONFIG)
    config["cnn"]["epochs"] = 2
    config["cnn"]["pretrained"] = False
    config["cnn"]["batch_size"] = 8
    result = train_and_eval_cnn(train_df, test_df, config)

    assert result["baseline"] in ("cnn_mobilenetv2", "cnn_vgg16")
    assert result["metrics"]["accuracy"] >= 0.0
    assert result["inference"]["mean_ms"] > 0
    assert result["epochs_trained"] <= 2
