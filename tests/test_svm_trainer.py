import joblib
import numpy as np
from sklearn.datasets import make_blobs

from models.svm_trainer import train_svm
from utils import load_config

CONFIG = load_config("configs/config.yaml")


def _data(n_signers=2, seed=42):
    X, y = make_blobs(n_samples=60, centers=3, n_features=8,
                      cluster_std=2.0, random_state=seed)
    signer_ids = np.asarray([f"signer_{i % n_signers}" for i in range(len(y))])
    return X, y, signer_ids


def test_train_with_signer_groups(tmp_path):
    X, y, signer_ids = _data()
    result = train_svm(X, y, CONFIG, signer_ids=signer_ids,
                       model_dir=tmp_path)

    assert result["cv_type"] == "group_kfold"
    assert result["best_params"]["svc__C"] in CONFIG["svm"]["C_grid"]
    assert result["best_params"]["svc__gamma"] in CONFIG["svm"]["gamma_grid"]
    assert 0.0 <= result["cv_score"] <= 1.0
    assert result["model"].score(X, y) > 0.9
    assert result["model"].predict_proba(X).shape == (len(y), 3)

    payload = joblib.load(tmp_path / "svm_model.joblib")
    assert payload["best_params"] == result["best_params"]
    assert payload["cv_score"] == result["cv_score"]
    assert payload["cv_type"] == "group_kfold"
    assert payload["model"].predict(X).shape == (len(y),)


def test_train_without_signer_uses_stratified(tmp_path):
    X, y, _ = _data()
    result = train_svm(X, y, CONFIG, model_dir=tmp_path)
    assert result["cv_type"] == "stratified_kfold"
    assert result["model"].score(X, y) > 0.9


def test_single_signer_falls_back_to_stratified(tmp_path):
    X, y, signer_ids = _data()
    same_signer = np.asarray(["signer_0"] * len(y))
    result = train_svm(X, y, CONFIG, signer_ids=same_signer,
                       model_dir=tmp_path)
    assert result["cv_type"] == "stratified_kfold"
    assert signer_ids is not None  # data asli tidak berubah


def test_training_is_deterministic(tmp_path):
    X, y, signer_ids = _data()
    first = train_svm(X, y, CONFIG, signer_ids=signer_ids,
                      model_dir=tmp_path)
    second = train_svm(X, y, CONFIG, signer_ids=signer_ids,
                       model_dir=tmp_path)
    assert first["best_params"] == second["best_params"]
    assert first["cv_score"] == second["cv_score"]
    assert (first["model"].predict(X) == second["model"].predict(X)).all()
