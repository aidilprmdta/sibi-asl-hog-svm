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
        return response.json(), None
    except ValueError:
        return None, PredictionError(
            response.status_code,
            "INVALID_RESPONSE",
            "Layanan mengembalikan respons yang tidak dapat dibaca.",
        )
