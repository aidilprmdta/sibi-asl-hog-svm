import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sibi_hogsvm.api.main import create_app
from sibi_hogsvm.config import Config

CFG = Config()


class StubPredictor:
    def predict_topk(self, img, cfg, top_k, crop):
        labels = ["L", "Y", "G", "A", "B", "C"]
        scores = [0.91, 0.05, 0.02, 0.01, 0.006, 0.004]
        return {
            "prediction": {"label": "L", "score": 0.91},
            "top_k": [
                {"label": label, "score": score}
                for label, score in zip(labels, scores)
            ][:top_k],
            "hand_detected": None if crop == "none" else True,
            "inference_ms": 14.2,
        }


@pytest.fixture
def client():
    app = create_app(CFG, predictor=StubPredictor())
    with TestClient(app) as c:
        yield c


def _png_bytes():
    img = np.full((64, 64, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is True
    assert "X-Request-ID" in r.headers


def test_prediction_not_loaded():
    app = create_app(CFG, predictor=None)
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "MODEL_NOT_LOADED"


def test_labels(client):
    r = client.get("/v1/labels")
    assert r.status_code == 200
    assert len(r.json()["labels"]) == 24
    assert r.json()["excluded"] == ["J", "Z"]


def test_models(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    assert r.json()["models"][0]["model_id"] == CFG.serve.model_id


def test_predict_model_not_found(client):
    r = client.post("/v1/predict",
                    files={"file": ("x.png", _png_bytes(), "image/png")},
                    data={"model_id": "tidak_ada"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "MODEL_NOT_FOUND"


def test_predict_ok(client):
    r = client.post("/v1/predict",
                    files={"file": ("x.png", _png_bytes(), "image/png")},
                    data={"top_k": "3"})
    assert r.status_code == 200
    body = r.json()
    assert r.headers["X-Request-ID"] == body["request_id"]
    assert body["prediction"]["label"] == "L"
    assert len(body["top_k"]) == 3
    scores = [c["score"] for c in body["top_k"]]
    assert scores == sorted(scores, reverse=True)
    assert body["hand_detected"] is None
    assert body["inference_ms"] >= 0


def test_predict_missing_file_validates(client):
    r = client.post("/v1/predict", data={"top_k": "3"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "VALIDATION_ERROR"


def test_predict_invalid_parameter_topk(client):
    r = client.post("/v1/predict",
                    files={"file": ("x.png", _png_bytes(), "image/png")},
                    data={"top_k": "9"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_PARAMETER"


def test_predict_invalid_parameter_topk_text(client):
    r = client.post("/v1/predict",
                    files={"file": ("x.png", _png_bytes(), "image/png")},
                    data={"top_k": "abc"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_PARAMETER"


def test_predict_invalid_parameter_crop(client):
    r = client.post("/v1/predict",
                    files={"file": ("x.png", _png_bytes(), "image/png")},
                    data={"crop": "banana"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_PARAMETER"


def test_predict_topk_five(client):
    r = client.post("/v1/predict",
                    files={"file": ("x.png", _png_bytes(), "image/png")},
                    data={"top_k": "5"})
    assert r.status_code == 200
    body = r.json()
    assert len(body["top_k"]) == 5
    assert body["prediction"] == body["top_k"][0]
    scores = [candidate["score"] for candidate in body["top_k"]]
    assert scores == sorted(scores, reverse=True)
    assert sum(scores) <= 1.0


def test_predict_too_large(client):
    big = b"\x00" * (6 * 1024 * 1024)
    r = client.post("/v1/predict",
                    files={"file": ("x.png", big, "image/png")})
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "IMAGE_TOO_LARGE"


def test_predict_unsupported_media_type(client):
    r = client.post("/v1/predict",
                    files={"file": ("x.gif", b"GIF89a", "image/gif")})
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_predict_invalid_image(client):
    # magic bytes PNG valid, tetapi isi rusak sehingga cv2.imdecode -> None
    bad = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    r = client.post("/v1/predict",
                    files={"file": ("x.png", bad, "image/png")})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_IMAGE"


def test_predict_not_loaded():
    app = create_app(CFG, predictor=None)
    with TestClient(app) as c:
        r = c.post("/v1/predict",
                   files={"file": ("x.png", _png_bytes(), "image/png")})
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "MODEL_NOT_LOADED"


def test_predict_internal_error_is_contract_safe():
    class RaisingPredictor:
        def predict_topk(self, img, cfg, top_k, crop):
            raise RuntimeError("detail rahasia")

    app = create_app(CFG, predictor=RaisingPredictor())
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/v1/predict",
                   files={"file": ("x.png", _png_bytes(), "image/png")})
        assert r.status_code == 500
        body = r.json()
        assert body["error"]["code"] == "INTERNAL_ERROR"
        assert "detail rahasia" not in r.text
