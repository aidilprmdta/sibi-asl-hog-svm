"""Training: pipeline berskala, CV group/stratified, dan artefak model."""
import json

import joblib
import numpy as np
import pytest

from sibi_hogsvm.config import Config
from sibi_hogsvm.train import fit_with_grid, make_pipeline, train_model


def _cfg():
    cfg = Config()
    cfg.svm.grid = {"C": [1.0, 4.0], "gamma": [0.01, 0.1]}
    return cfg


def _data(signers=("signer_0", "signer_1")):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 6)).astype(np.float32)
    y = np.repeat(["A", "B", "C"], 8)
    groups = np.tile(list(signers), len(y) // len(signers))
    return X, y, groups


def test_pipeline_has_scaler_and_svc():
    pipeline = make_pipeline(prob=True, random_state=7)
    assert list(pipeline.named_steps) == ["scaler", "svc"]
    assert pipeline.named_steps["svc"].probability is True
    assert pipeline.named_steps["svc"].kernel == "rbf"
    assert pipeline.named_steps["svc"].random_state == 7


def test_train_model_saves_artifacts(tmp_path):
    X, y, groups = _data()
    cfg = _cfg()
    output = tmp_path / "hogsvm-sibi-64-v1"

    model, best_params, cv_score, saved = train_model(
        X, y, groups, cfg, output
    )
    assert saved == output
    assert model.named_steps["svc"].probability is True
    for name in ("model.joblib", "config.json", "metrics.json"):
        assert (output / name).is_file()

    loaded = joblib.load(output / "model.joblib")
    assert loaded.predict_proba(X[:3]).shape == (3, 3)
    assert loaded.predict_proba(X[:3]).sum(axis=1) == pytest.approx(
        np.ones(3)
    )

    payload = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert payload["seed"] == 42
    assert payload["model_id"] == cfg.serve.model_id
    assert set(payload["svm"]["best_params"]) == {"svc__C", "svc__gamma"}
    assert payload["config"]["svm"]["kernel"] == "rbf"
    assert payload["config"]["labels"] == cfg.labels

    metrics = json.loads(
        (output / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["cv_macro_f1"] == pytest.approx(cv_score)
    assert metrics["trained_samples"] == len(y)
    assert metrics["best_params"] == best_params


def test_fit_with_grid_uses_stratified_cv_without_signers():
    X, y, _ = _data()
    model, best_params, cv_score = fit_with_grid(
        X, y, None, _cfg().svm.grid, n_splits=2, random_state=42
    )
    assert 0.0 <= cv_score <= 1.0
    assert set(best_params) == {"svc__C", "svc__gamma"}
    assert model.named_steps["svc"].probability is True
