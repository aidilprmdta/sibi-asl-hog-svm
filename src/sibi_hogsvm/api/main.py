"""FastAPI application implementing the SIBI HOG-SVM contract."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ..config import Config
from .errors import ApiError, register_error_handlers
from .schemas import Candidate, PredictResponse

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
    max_upload_bytes = config.serve.max_upload_mb * 1024 * 1024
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
        svm_params = getattr(predictor, "svm_params", {}) if predictor else {}
        metrics = getattr(predictor, "metrics", {}) if predictor else {}
        random_metrics = metrics.get("random_split", {})
        return {"models": [{"model_id": config.serve.model_id,
                             "trained_on": config.serve.trained_on,
                             "input_size": [config.preprocess.size] * 2,
                             "hog": {"orientations": config.hog.orientations,
                                     "pixels_per_cell": config.hog.pixels_per_cell,
                                     "cells_per_block": config.hog.cells_per_block,
                                     "block_norm": config.hog.block_norm},
                             "svm": {"kernel": svm_params.get(
                                         "kernel", config.svm.kernel),
                                     "C": svm_params.get("C"),
                                     "gamma": svm_params.get("gamma")},
                             "metrics": {
                                 "random_split_accuracy":
                                     random_metrics.get("accuracy"),
                                 "leave_one_signer_out_accuracy":
                                     metrics.get(
                                         "leave_one_signer_out_accuracy"
                                     ),
                             },
                             "default": True}]}

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(request: Request, file: UploadFile = File(...),
                      model_id: str = Form(None),
                      top_k: int | None = Form(None),
                      crop: str = Form("none")):
        if model_id is not None and model_id != config.serve.model_id:
            raise ApiError(404, "MODEL_NOT_FOUND")
        if crop not in ("none", "auto"):
            raise ApiError(400, "INVALID_PARAMETER",
                           "crop harus 'none' atau 'auto'.")
        top_k_value = (
            top_k if top_k is not None else config.serve.default_top_k
        )
        if not 1 <= top_k_value <= 5:
            raise ApiError(400, "INVALID_PARAMETER",
                           "top_k harus antara 1 dan 5.")

        data = await file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise ApiError(413, "IMAGE_TOO_LARGE")
        if _detect_format(data) is None:
            raise ApiError(415, "UNSUPPORTED_MEDIA_TYPE")

        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                           cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ApiError(400, "INVALID_IMAGE")

        if app.state.predictor is None:
            raise ApiError(503, "MODEL_NOT_LOADED")

        result = app.state.predictor.predict_topk(
            img, config, top_k_value, crop
        )
        ordered = sorted(
            result["top_k"],
            key=lambda candidate: candidate["score"],
            reverse=True,
        )[:top_k_value]
        if len(ordered) != top_k_value:
            raise ApiError(500, "INTERNAL_ERROR")
        return PredictResponse(
            request_id=request.state.request_id,
            model_id=model_id or config.serve.model_id,
            prediction=Candidate(**ordered[0]),
            top_k=[Candidate(**candidate) for candidate in ordered],
            hand_detected=result["hand_detected"],
            inference_ms=result["inference_ms"],
        )

    return app
