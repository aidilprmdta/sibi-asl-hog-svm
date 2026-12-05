"""HTTP client helpers for the Streamlit demo."""
from __future__ import annotations

from dataclasses import dataclass

import requests


@dataclass(frozen=True)
class PredictionError:
    status_code: int
    code: str
    message: str


def predict_image(
    api_base: str,
    file_bytes: bytes,
    name: str,
    top_k: int = 3,
    crop: str = "none",
    timeout: float = 20.0,
) -> tuple[dict | None, PredictionError | None]:
    try:
        response = requests.post(
            f"{api_base.rstrip('/')}/v1/predict",
            files={"file": (name, file_bytes)},
            data={"top_k": str(top_k), "crop": crop},
            timeout=timeout,
        )
    except requests.Timeout:
        return None, PredictionError(0, "REQUEST_TIMEOUT",
                                     "Permintaan ke layanan terlalu lama.")
    except requests.ConnectionError:
        return None, PredictionError(0, "CONNECTION_ERROR",
                                     "Layanan tidak dapat dijangkau.")
    except requests.RequestException:
        return None, PredictionError(
            0, "REQUEST_ERROR", "Permintaan ke layanan gagal."
        )

    if not response.ok:
        code = "API_ERROR"
        message = "Permintaan prediksi gagal."
        try:
            error = response.json().get("error", {})
            code = error.get("code", code)
            message = error.get("message", message)
        except (ValueError, AttributeError):
            pass
        return None, PredictionError(response.status_code, code, message)

    try:
        result = response.json()
    except ValueError:
        return None, PredictionError(
            response.status_code,
            "INVALID_RESPONSE",
            "Layanan mengembalikan respons yang tidak dapat dibaca.",
        )
    if not _is_prediction_response(result):
        return None, PredictionError(
            response.status_code,
            "INVALID_RESPONSE",
            "Layanan mengembalikan data prediksi yang tidak lengkap.",
        )
    return result, None


def _is_prediction_response(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    prediction = value.get("prediction")
    candidates = value.get("top_k")
    if not isinstance(prediction, dict) or not isinstance(candidates, list):
        return False
    if not candidates or not isinstance(value.get("model_id"), str):
        return False
    if not isinstance(prediction.get("label"), str):
        return False
    if not isinstance(prediction.get("score"), (int, float)):
        return False
    if not all(
        isinstance(candidate, dict)
        and isinstance(candidate.get("label"), str)
        and isinstance(candidate.get("score"), (int, float))
        for candidate in candidates
    ):
        return False
    hand_detected = value.get("hand_detected")
    return (
        hand_detected is None or isinstance(hand_detected, bool)
    ) and isinstance(value.get("inference_ms"), (int, float))
