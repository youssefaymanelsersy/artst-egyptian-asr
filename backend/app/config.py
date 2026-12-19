"""Environment-backed settings for the inference API."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _optional_env(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


@dataclass(frozen=True)
class Settings:
    artst_model_id: str
    whisper_model_id: str | None
    device: str
    artst_num_beams: int
    artst_max_length: int
    max_upload_mb: int
    max_audio_seconds: int
    cors_origins: tuple[str, ...]

    @classmethod
    def from_environment(cls) -> "Settings":
        origins = tuple(
            origin.strip()
            for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
            if origin.strip()
        )
        return cls(
            artst_model_id=os.getenv("ARTST_MODEL_ID", "youssefayman1/artst-egyptian-asr"),
            whisper_model_id=_optional_env("WHISPER_MODEL_ID"),
            device=os.getenv("DEVICE", "auto").lower(),
            artst_num_beams=int(os.getenv("ARTST_NUM_BEAMS", "4")),
            artst_max_length=int(os.getenv("ARTST_MAX_LENGTH", "550")),
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "20")),
            max_audio_seconds=int(os.getenv("MAX_AUDIO_SECONDS", "300")),
            cors_origins=origins,
        )
