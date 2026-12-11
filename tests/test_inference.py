"""Predictor: muat artefak sekali, Top-K terurut, dan flag confidence."""
import cv2
import pytest

from sibi_hogsvm.inference.predictor import SignLanguagePredictor
from sibi_hogsvm.train import save_artifacts


def _saved_model(tmp_path, model, config, metrics=None):
    return save_artifacts(
        tmp_path / "model", model, config, {"svc__C": 1.0}, metrics or {}
    )


def test_predictor_loads_artifacts_and_returns_sorted_topk(
    tmp_path, synthetic_model, config, fixture_images
):
    saved = _saved_model(tmp_path, synthetic_model, config)
    predictor = SignLanguagePredictor(saved / "model.joblib")

    assert predictor.config.hog.orientations == config.hog.orientations
    assert predictor.confidence_threshold == pytest.approx(
        config.serve.confidence_threshold
    )

    image = cv2.imread(str(fixture_images / "ok_L.png"), cv2.IMREAD_UNCHANGED)
    result = predictor.predict_image(image, top_k=3)
    scores = [candidate["score"] for candidate in result["top_k"]]
    assert len(result["top_k"]) == 3
    assert scores == sorted(scores, reverse=True)
    assert result["prediction"] == result["top_k"][0]
    assert result["is_confident"] == bool(
        scores[0] >= predictor.confidence_threshold
    )
    assert result["inference_ms"] >= 0.0


def test_predictor_honours_confidence_threshold(
    tmp_path, synthetic_model, config, fixture_images
):
    strict = config.model_copy(deep=True)
    strict.serve.confidence_threshold = 1.0
    saved = _saved_model(tmp_path, synthetic_model, strict)
    predictor = SignLanguagePredictor(saved / "model.joblib")

    image = cv2.imread(str(fixture_images / "ok_L.png"), cv2.IMREAD_UNCHANGED)
    result = predictor.predict_image(image)
    assert result["is_confident"] is (
        result["top_k"][0]["score"] >= 1.0
    )


def test_predict_topk_stays_api_compatible(
    tmp_path, synthetic_model, config, fixture_images
):
    saved = _saved_model(tmp_path, synthetic_model, config)
    predictor = SignLanguagePredictor(saved / "model.joblib")
    image = cv2.imread(str(fixture_images / "ok_L.png"), cv2.IMREAD_UNCHANGED)

    result = predictor.predict_topk(image, config, 2, crop="none")
    assert len(result["top_k"]) == 2
    assert result["prediction"] == result["top_k"][0]
    assert result["hand_detected"] is None
    assert result["inference_ms"] >= 0.0
