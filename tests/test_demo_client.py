from sibi_hogsvm.demo.client import predict_image


class StubResponse:
    ok = True
    status_code = 200

    def json(self):
        return {
            "request_id": "id",
            "model_id": "hogsvm-sibi-64-v1",
            "prediction": {"label": "A", "score": 0.8},
            "top_k": [{"label": "A", "score": 0.8}],
            "hand_detected": None,
            "inference_ms": 1.0,
        }


def test_demo_predicts(monkeypatch):
    called = {}

    def fake_post(url, **kwargs):
        called["url"] = url
        called["kwargs"] = kwargs
        return StubResponse()

    monkeypatch.setattr("sibi_hogsvm.demo.client.requests.post", fake_post)
    result, error = predict_image(
        "http://localhost:8000/",
        b"png",
        "hand.png",
        top_k=5,
        crop="auto",
    )

    assert error is None
    assert result["prediction"]["label"] == "A"
    assert called["url"] == "http://localhost:8000/v1/predict"
    assert called["kwargs"]["data"] == {"top_k": "5", "crop": "auto"}


def test_demo_api_error(monkeypatch):
    class ErrorResponse:
        ok = False
        status_code = 404

        def json(self):
            return {"error": {"code": "MODEL_NOT_FOUND",
                              "message": "Model tidak ditemukan."}}

    monkeypatch.setattr(
        "sibi_hogsvm.demo.client.requests.post",
        lambda *args, **kwargs: ErrorResponse(),
    )
    result, error = predict_image("http://localhost:8000", b"png", "hand.png")

    assert result is None
    assert error is not None
    assert error.code == "MODEL_NOT_FOUND"


def test_demo_rejects_malformed_success_response(monkeypatch):
    class MalformedResponse(StubResponse):
        def json(self):
            return {"prediction": {"label": "A", "score": 0.8}}

    monkeypatch.setattr(
        "sibi_hogsvm.demo.client.requests.post",
        lambda *args, **kwargs: MalformedResponse(),
    )
    result, error = predict_image(
        "http://localhost:8000", b"png", "hand.png"
    )
    assert result is None
    assert error is not None
    assert error.code == "INVALID_RESPONSE"


def test_demo_network_error_is_user_facing(monkeypatch):
    import requests

    def timeout(*args, **kwargs):
        raise requests.Timeout()

    monkeypatch.setattr("sibi_hogsvm.demo.client.requests.post", timeout)
    result, error = predict_image(
        "http://localhost:8000", b"png", "hand.png"
    )
    assert result is None
    assert error is not None
    assert error.code == "REQUEST_TIMEOUT"


