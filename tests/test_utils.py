import os
import random

import numpy as np

from utils import load_config, log_library_versions, set_global_seed


def test_load_config_reads_central_yaml():
    config = load_config("configs/config.yaml")
    assert config["seed"] == 42
    assert len(config["classes"]) == 24
    assert "J" not in config["classes"]
    assert "Z" not in config["classes"]
    assert config["preprocessing"]["img_size"] == [128, 128]
    assert config["preprocessing"]["use_hsv_skin_seg"] is False
    assert config["hog"]["block_norm"] == "L2-Hys"
    assert config["svm"]["decision_function_shape"] == "ovo"
    assert config["svm"]["C_grid"] == [0.1, 1, 10, 100]


def test_set_global_seed_is_reproducible():
    set_global_seed(42)
    first = (random.random(), float(np.random.rand()))
    set_global_seed(42)
    second = (random.random(), float(np.random.rand()))
    assert first == second
    assert os.environ["PYTHONHASHSEED"] == "42"


def test_log_library_versions_writes_log(tmp_path):
    log_path = tmp_path / "experiment_log.txt"
    returned = log_library_versions(log_path)
    text = log_path.read_text(encoding="utf-8")
    assert returned == str(log_path)
    for label in ("scikit-learn", "scikit-image", "opencv-python"):
        assert label in text
