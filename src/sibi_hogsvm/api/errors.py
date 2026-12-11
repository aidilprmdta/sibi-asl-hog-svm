"""Unified API error format and exceptions."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .schemas import ErrorBody, ErrorResponse

# HTTP status -> code mapping per contract.
ERROR_CODES = {
    400: "INVALID_IMAGE",
    404: "MODEL_NOT_FOUND",
    413: "IMAGE_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "VALIDATION_ERROR",
    503: "MODEL_NOT_LOADED",
    500: "INTERNAL_ERROR",
}

DEFAULT_MESSAGES = {
    "INVALID_IMAGE": "File tidak dapat dibaca sebagai gambar.",
    "INVALID_PARAMETER": "Parameter tidak valid.",
    "MODEL_NOT_FOUND": "Model tidak ditemukan.",
    "IMAGE_TOO_LARGE": "Ukuran file melebihi batas.",
    "UNSUPPORTED_MEDIA_TYPE": "Format gambar tidak didukung.",
    "VALIDATION_ERROR": "Permintaan tidak valid.",
    "MODEL_NOT_LOADED": "Model belum dimuat.",
    "TTS_UNAVAILABLE": "Mesin TTS tidak tersedia.",
    "INTERNAL_ERROR": "Terjadi kesalahan internal.",
}


class ApiError(Exception):
    """An error that carries an HTTP status and a contract code."""

    def __init__(self, status_code: int, code: str,
                 message: str | None = None):
        self.status_code = status_code
        self.code = code
        self.message = message or DEFAULT_MESSAGES.get(code, "Terjadi kesalahan.")


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error_handler(request: Request, exc: ApiError):
        request_id = request.state.request_id if hasattr(
            request.state, "request_id") else ""
        body = ErrorResponse(error=ErrorBody(
            code=exc.code, message=exc.message, request_id=request_id))
        return JSONResponse(status_code=exc.status_code,
                            content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError):
        request_id = request.state.request_id if hasattr(
            request.state, "request_id") else ""
        invalid_top_k = any(
            error.get("loc", ())[-1:] == ("top_k",)
            for error in exc.errors()
        )
        status_code = 400 if invalid_top_k else 422
        code = "INVALID_PARAMETER" if invalid_top_k else "VALIDATION_ERROR"
        message = (
            "top_k harus berupa bilangan bulat antara 1 dan 5."
            if invalid_top_k else DEFAULT_MESSAGES["VALIDATION_ERROR"]
        )
        body = ErrorResponse(error=ErrorBody(
            code=code, message=message,
            request_id=request_id))
        return JSONResponse(status_code=status_code, content=body.model_dump())

    @app.exception_handler(Exception)
    async def _generic_handler(request: Request, exc: Exception):
        request_id = request.state.request_id if hasattr(
            request.state, "request_id") else ""
        body = ErrorResponse(error=ErrorBody(
            code="INTERNAL_ERROR", message=DEFAULT_MESSAGES["INTERNAL_ERROR"],
            request_id=request_id))
        return JSONResponse(status_code=500, content=body.model_dump())
