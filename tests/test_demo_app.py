from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


APP_PATH = (
    Path(__file__).resolve().parents[1]
    / r"src\sibi_hogsvm\demo\app.py"
)
PREDICTION = {
    "request_id": "test-request",
    "model_id": "hogsvm-sibi-64-v1",
    "prediction": {"label": "A", "score": 0.9},
    "top_k": [{"label": "A", "score": 0.9}],
    "hand_detected": None,
    "inference_ms": 1.0,
}


def test_demo_upload_renders_prediction():
    with patch(
        "sibi_hogsvm.demo.client.predict_image",
        return_value=(PREDICTION, None),
    ):
        app = AppTest.from_file(APP_PATH).run()
        app.file_uploader[0].upload("hand.png", b"image bytes").run()

    assert not app.exception
    assert not app.error
    assert app.subheader[-1].value == ":blue[Prediksi: A]"
    assert len(app.progress) == 1


def test_demo_api_error_shows_message_and_retry_is_safe():
    from sibi_hogsvm.demo.client import PredictionError

    error = PredictionError(
        0, "CONNECTION_ERROR", "Layanan tidak dapat dijangkau."
    )
    with patch(
        "sibi_hogsvm.demo.client.predict_image",
        return_value=(None, error),
    ):
        app = AppTest.from_file(APP_PATH).run()
        app.file_uploader[0].upload("hand.png", b"image bytes").run()
        assert not app.exception
        assert app.error[0].value == error.message
        app.button[0].click().run()

    assert not app.exception
    assert len(app.button) == 1
