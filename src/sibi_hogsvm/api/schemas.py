"""Pydantic schemas matching the API contract."""
from __future__ import annotations

from pydantic import BaseModel


class Candidate(BaseModel):
    label: str
    score: float


class PredictResponse(BaseModel):
    request_id: str
    model_id: str
    prediction: Candidate
    top_k: list[Candidate]
    hand_detected: bool | None
    inference_ms: float


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody
