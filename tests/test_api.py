"""Skenario API A-01..A-18 sesuai API Contract v0.3."""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sibi_hogsvm.api.main import create_app
from sibi_hogsvm.config import Config
from sibi_hogsvm.train import save_artifacts

CFG = Config()
LABELS = ["L", "Y", "G", "A", "B", "C", "D"]
SCORES = [0.91, 0.05, 0.02, 0.006, 0.004, 0.003, 0.001]


class StubPredictor:
    def __init__(self):
        self.svm_params = {"kernel": "rbf", "C": 4.0, "gamma": 0.01}
        self.metrics = {
            "random_split": {"accuracy": 0.93},
            "leave_one_signer_out_accuracy": 0.88,
        }

    def predict_topk(self, img, cfg, top_k, crop):
        top = [
            {"label": label, "score": score}
            for label, score in zip(LABELS, SCORES)
        ][:top_k]
        return {
            "prediction": top[0],
            "top_k": top,
            "hand_detected": None if crop == "none" else True,
            "inference_ms": 12.5,
        }


class LowConfidencePredictor(StubPredictor):
    def predict_topk(self, img, cfg, top_k, crop):
        top = [
            {"label": "L", "score": 0.42},
            {"label": "Y", "score": 0.31},
            {"label": "G", "score": 0.22},
        ][:top_k]
        return {
            "prediction": top[0],
            "top_k": top,
            "hand_detected": None,
            "inference_ms": 9.0,
        }


class FakeTTS:
    def __init__(self, available: bool = True) -> None:
        self.available = available
        self.spoken: list[tuple] = []
        self.closed = False

    def speak(self, text, mode="sentence", rate=None):
        self.spoken.append((text, mode, rate))
        return self.available

    def close(self) -> None:
        self.closed = True


def _png_bytes() -> bytes:
    image = np.full((64, 64, 3), 200, dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


def _post_predict(client, data, content=None, name="x.png",
                  media="image/png"):
    return client.post(
        "/v1/predict",
        files={"file": (name, _png_bytes() if content is None else content,
                        media)},
        data=data,
    )


@pytest.fixture
def tts():
    return FakeTTS()


@pytest.fixture
def client(tts):
    app = create_app(CFG, predictor=StubPredictor(), tts=tts)
    with TestClient(app) as test_client:
        yield test_client


def test_a01_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_id"] == CFG.serve.model_id
    assert body["tts_available"] is True
    assert "X-Request-ID" in response.headers


def test_a02_health_model_not_loaded(tmp_path):
    app = create_app(CFG, predictor=None, tts=FakeTTS(available=False),
                     model_path=tmp_path / "tidak_ada.joblib")
    with TestClient(app) as test_client:
        response = test_client.get("/health")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_NOT_LOADED"


def test_a03_lifespan_loads_default_model(tmp_path, synthetic_model, tts):
    saved = save_artifacts(tmp_path / "model", synthetic_model, CFG,
                           {"svc__C": 1.0}, {})
    app = create_app(CFG, tts=tts, model_path=saved / "model.joblib")
    with TestClient(app) as test_client:
        health = test_client.get("/health")
        models = test_client.get("/v1/models")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    assert models.status_code == 200
    assert models.json()["models"][0]["model_id"] == CFG.serve.model_id


def test_a04_labels(client):
    response = client.get("/v1/labels")
    assert response.status_code == 200
    body = response.json()
    assert len(body["labels"]) == 24
    assert "J" not in body["labels"] and "Z" not in body["labels"]
    assert body["excluded"] == ["J", "Z"]


def test_a05_models(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    model = response.json()["models"][0]
    assert model["default"] is True
    assert model["input_size"] == [CFG.preprocess.size] * 2
    assert model["hog"]["orientations"] == CFG.hog.orientations
    assert model["hog"]["block_norm"] == CFG.hog.block_norm
    assert model["svm"]["kernel"] == "rbf"
    assert model["svm"]["C"] == 4.0
    assert model["metrics"]["random_split_accuracy"] == 0.93


def test_a06_predict_ok(client):
    response = _post_predict(client, {"top_k": "3"})
    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert body["prediction"] == body["top_k"][0]
    assert body["prediction"]["label"] == "L"
    scores = [candidate["score"] for candidate in body["top_k"]]
    assert scores == sorted(scores, reverse=True)
    assert body["hand_detected"] is None
    assert body["inference_ms"] >= 0


def test_a07_predict_top_k_five(client):
    response = _post_predict(client, {"top_k": "5"})
    assert response.status_code == 200
    body = response.json()
    assert len(body["top_k"]) == 5
    assert body["prediction"] == body["top_k"][0]
    scores = [candidate["score"] for candidate in body["top_k"]]
    assert scores == sorted(scores, reverse=True)
    assert sum(scores) <= 1.0


def test_a08_predict_top_k_out_of_range(client):
    response = _post_predict(client, {"top_k": "9"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "INVALID_PARAMETER"
    assert "top_k" in error["message"]
    assert "request_id" in error


def test_a09_predict_top_k_not_integer(client):
    response = _post_predict(client, {"top_k": "abc"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "INVALID_PARAMETER"
    assert "top_k" in error["message"]


def test_a10_predict_invalid_crop(client):
    response = _post_predict(client, {"crop": "banana"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "INVALID_PARAMETER"
    assert "crop" in error["message"]


def test_a11_predict_model_not_found(client):
    response = _post_predict(client, {"model_id": "tidak_ada"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "MODEL_NOT_FOUND"


def test_a12_predict_too_large(client):
    big = b"\x00" * (6 * 1024 * 1024)
    response = _post_predict(client, {}, content=big)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "IMAGE_TOO_LARGE"


def test_a13_request_id_on_success_and_error(client):
    ok = _post_predict(client, {"top_k": "1"})
    assert ok.json()["request_id"] == ok.headers["X-Request-ID"]
    bad = _post_predict(client, {"crop": "salah"})
    error = bad.json()["error"]
    assert error["request_id"] == bad.headers["X-Request-ID"]
    assert error["request_id"]


def test_a14_unsupported_media_type(client):
    response = _post_predict(
        client, {}, content=b"GIF89a", name="x.gif", media="image/gif"
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_a15_invalid_image(client):
    bad = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    response = _post_predict(client, {}, content=bad)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_IMAGE"


def test_a16_missing_file_validation_error(client):
    response = client.post("/v1/predict", data={"top_k": "3"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert "request_id" in error


def test_a17_predict_speak_uses_tts_when_confident(client, tts):
    response = _post_predict(
        client, {"top_k": "1", "speak": "true"}
    )
    assert response.status_code == 200
    assert tts.spoken == [("L", "char", CFG.serve.tts_rate)]

    quiet_app = create_app(CFG, predictor=LowConfidencePredictor(),
                           tts=tts)
    with TestClient(quiet_app) as quiet_client:
        quiet_client.post("/v1/predict",
                          files={"file": ("x.png", _png_bytes(),
                                          "image/png")},
                          data={"speak": "true"})
    assert len(tts.spoken) == 1


def test_a18_tts_speak_endpoint(client, tts):
    response = client.post(
        "/v1/tts/speak",
        json={"text": "HALO", "mode": "sentence", "rate": 150},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "speaking_async"
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert tts.spoken[-1] == ("HALO", "sentence", 150)

    unavailable = create_app(CFG, predictor=StubPredictor(),
                             tts=FakeTTS(available=False))
    with TestClient(unavailable) as quiet_client:
        blocked = quiet_client.post(
            "/v1/tts/speak", json={"text": "HALO"}
        )
    assert blocked.status_code == 503
    assert blocked.json()["error"]["code"] == "TTS_UNAVAILABLE"

    for payload in (
        {"text": ""},
        {"text": "HALO", "mode": "kata"},
        {"text": "HALO", "rate": 999},
        {"mode": "sentence"},
    ):
        response = client.post("/v1/tts/speak", json=payload)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_a19_internal_error_stays_contract_safe():
    class RaisingPredictor:
        def predict_topk(self, img, cfg, top_k, crop):
            raise RuntimeError("detail rahasia")

    app = create_app(CFG, predictor=RaisingPredictor(),
                     tts=FakeTTS(available=False))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.post(
            "/v1/predict",
            files={"file": ("x.png", _png_bytes(), "image/png")},
        )
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "INTERNAL_ERROR"
    assert "detail rahasia" not in response.text
