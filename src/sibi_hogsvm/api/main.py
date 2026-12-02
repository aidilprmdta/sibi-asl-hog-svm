"""FastAPI application implementing the SIBI HOG-SVM contract."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..config import Config
from .errors import ApiError, register_error_handlers
from .schemas import Candidate, PredictResponse

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
_ALLOWED_MAGIC = {
    b"\xff\xd8\xff": "jpeg",
    b"\x89PNG": "png",
}


def _detect_format(data: bytes) -> str | None:
    for magic, fmt in _ALLOWED_MAGIC.items():
        if data[: len(magic)] == magic:
            return fmt
    return None


def create_app(config: Config, predictor=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield

    app = FastAPI(title="SIBI ASL HOG-SVM Service", version="v1",
                  lifespan=lifespan)
    app.state.config = config
    app.state.predictor = predictor
    app.add_middleware(
        CORSMiddleware, allow_origins=["http://localhost:8501"],
        allow_methods=["*"], allow_headers=["*"])
    register_error_handlers(app)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.get("/health")
    async def health():
        if app.state.predictor is None:
            raise ApiError(503, "MODEL_NOT_LOADED")
        return {"status": "ok", "model_loaded": True,
                "model_id": config.serve.model_id}

    @app.get("/v1/labels")
    async def labels():
        return {"labels": config.labels, "excluded": ["J", "Z"],
                "note": "J dan Z dikecualikan karena berupa gerakan (dinamis)."}

    @app.get("/v1/models")
    async def models():
        return {"models": [{"model_id": config.serve.model_id,
                             "trained_on": config.serve.trained_on,
                             "input_size": [config.preprocess.size] * 2,
                             "hog": {"orientations": config.hog.orientations,
                                     "pixels_per_cell": config.hog.pixels_per_cell,
                                     "cells_per_block": config.hog.cells_per_block,
                                     "block_norm": config.hog.block_norm},
                             "svm": {"kernel": config.svm.kernel,
                                     "C": None, "gamma": None},
                             "metrics": {"random_split_accuracy": None,
                                         "leave_one_signer_out_accuracy": None},
                             "default": True}]}

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(request: Request, file: UploadFile = File(...),
                      model_id: str = Form(None),
                      top_k: int = Form(3),
                      crop: str = Form("none")):
        if crop not in ("none", "auto"):
            raise ApiError(400, "INVALID_PARAMETER",
                           "crop harus 'none' atau 'auto'.")
        if not 1 <= top_k <= 5:
            raise ApiError(400, "INVALID_PARAMETER",
                           "top_k harus antara 1 dan 5.")

        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise ApiError(413, "IMAGE_TOO_LARGE")
        if _detect_format(data) is None:
            raise ApiError(415, "UNSUPPORTED_MEDIA_TYPE")

        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                           cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ApiError(400, "INVALID_IMAGE")

        if app.state.predictor is None:
            raise ApiError(503, "MODEL_NOT_LOADED")

        result = app.state.predictor.predict_topk(img, config, top_k, crop)
        return PredictResponse(
            request_id=request.state.request_id,
            model_id=model_id or config.serve.model_id,
            prediction=Candidate(**result["prediction"]),
            top_k=[Candidate(**c) for c in result["top_k"]],
            hand_detected=result["hand_detected"],
            inference_ms=result["inference_ms"],
        )

    return app
