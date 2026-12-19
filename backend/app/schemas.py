from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class ModelName(str, Enum):
    artst = "artst"
    whisper = "whisper"


class ModelInfo(BaseModel):
    name: ModelName
    model_id: str | None
    status: str
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    device: str
    models: list[ModelInfo]


class TranscriptionResponse(BaseModel):
    model: ModelName
    model_id: str
    transcript: str
    duration_seconds: float
    decoding: str


class CompareResponse(BaseModel):
    duration_seconds: float
    results: list[TranscriptionResponse]
