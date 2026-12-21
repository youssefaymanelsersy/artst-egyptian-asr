"""Thread-safe, process-local model lifecycle management."""
from __future__ import annotations

import threading
from dataclasses import dataclass

from .config import Settings
from .errors import ModelUnavailableError
from .models.artst import ArTSTEngine
from .models.whisper import WhisperEngine


@dataclass
class ModelState:
    name: str
    model_id: str | None
    status: str
    detail: str | None = None


class ModelManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self.artst = ArTSTEngine(
            model_id=settings.artst_model_id,
            device_preference=settings.device,
            beams=settings.artst_num_beams,
            max_length=settings.artst_max_length,
        )
        self.whisper = WhisperEngine(
            settings.whisper_model_id,
            device_preference=settings.device,
        )
        self._states = {
            "artst": ModelState("artst", settings.artst_model_id, "configured"),
            "whisper": ModelState(
                "whisper",
                settings.whisper_model_id,
                "configured" if settings.whisper_model_id else "unconfigured",
                None if settings.whisper_model_id else "WHISPER_MODEL_ID is not configured.",
            ),
        }

    def preload_artst(self) -> None:
        with self._lock:
            state = self._states["artst"]
            state.status = "loading"
            try:
                self.artst.load()
            except Exception as error:
                state.status = "error"
                state.detail = str(error)
                raise
            state.status = "ready"
            state.detail = None

    def model_states(self) -> list[ModelState]:
        return list(self._states.values())

    def transcribe(self, model_name: str, waveform) -> tuple[str, str]:
        if model_name == "artst":
            state = self._states["artst"]
            if state.status != "ready":
                raise ModelUnavailableError("ArTST is not ready. Check /health for the loading error.")
            return self.artst.transcribe(waveform), self.artst.model_id

        if model_name == "whisper":
            state = self._states["whisper"]
            if not self.settings.whisper_model_id:
                raise ModelUnavailableError("Whisper is not configured. Set WHISPER_MODEL_ID.")
            if state.status != "ready":
                with self._lock:
                    if state.status != "ready":
                        state.status = "loading"
                        try:
                            self.whisper.load()
                        except Exception as error:
                            state.status = "error"
                            state.detail = str(error)
                            raise ModelUnavailableError(
                                f"Whisper could not be loaded: {error}"
                            ) from error
                        state.status = "ready"
                        state.detail = None
            return self.whisper.transcribe(waveform), self.whisper.model_id

        raise ModelUnavailableError(f"Unknown model: {model_name}")
