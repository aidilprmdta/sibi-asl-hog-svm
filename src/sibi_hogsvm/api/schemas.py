"""Pydantic schemas matching the API contract."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Candidate(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    request_id: str
    model_id: str
    prediction: Candidate
    top_k: list[Candidate]
    hand_detected: bool | None
    inference_ms: float


class TtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200)
    mode: Literal["char", "word", "sentence"] = "sentence"
    rate: int | None = Field(default=None, ge=50, le=400)


class TtsResponse(BaseModel):
    status: Literal["speaking_async"] = "speaking_async"
    request_id: str


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody

