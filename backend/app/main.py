"""FastAPI application for unified Egyptian Arabic ASR inference."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .audio import prepare_upload
from .config import Settings
from .errors import AudioValidationError, ModelUnavailableError
from .manager import ModelManager
from .schemas import CompareResponse, HealthResponse, ModelInfo, ModelName, TranscriptionResponse


def _model_info(manager: ModelManager) -> list[ModelInfo]:
    return [ModelInfo(**state.__dict__) for state in manager.model_states()]


def create_app() -> FastAPI:
    settings = Settings.from_environment()
    manager = ModelManager(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # ArTST is loaded once at startup and reused by all requests in this worker.
        await run_in_threadpool(manager.preload_artst)
        yield

    api = FastAPI(
        title="Unified Egyptian Arabic ASR API",
        version="0.1.0",
        lifespan=lifespan,
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @api.exception_handler(AudioValidationError)
    async def audio_error_handler(_, error: AudioValidationError):
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @api.exception_handler(ModelUnavailableError)
    async def model_error_handler(_, error: ModelUnavailableError):
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @api.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        models = _model_info(manager)
        healthy = next(model.status == "ready" for model in models if model.name == ModelName.artst)
        return HealthResponse(status="ok" if healthy else "degraded", device=manager.artst.device if healthy else settings.device, models=models)

    @api.get("/models", response_model=list[ModelInfo])
    async def models() -> list[ModelInfo]:
        return _model_info(manager)

    async def uploaded_audio(audio: UploadFile):
        return await prepare_upload(
            audio,
            max_upload_mb=settings.max_upload_mb,
            max_audio_seconds=settings.max_audio_seconds,
        )

    def result_for(model: ModelName, prepared) -> TranscriptionResponse:
        transcript, model_id = manager.transcribe(model.value, prepared.waveform)
        decoding = (
            f"beam search (num_beams={settings.artst_num_beams}, max_length={settings.artst_max_length})"
            if model is ModelName.artst
            else "configured by Whisper checkpoint"
        )
        return TranscriptionResponse(
            model=model,
            model_id=model_id,
            transcript=transcript,
            duration_seconds=round(prepared.duration_seconds, 3),
            decoding=decoding,
        )

    @api.post("/transcribe", response_model=TranscriptionResponse)
    async def transcribe(
        audio: UploadFile = File(...),
        model: ModelName = Form(...),
    ) -> TranscriptionResponse:
        prepared = await uploaded_audio(audio)
        return await run_in_threadpool(result_for, model, prepared)

    @api.post("/compare", response_model=CompareResponse)
    async def compare(audio: UploadFile = File(...)) -> CompareResponse:
        prepared = await uploaded_audio(audio)
        # Intentionally sequential: concurrent generation can duplicate GPU memory peaks.
        artst_result = await run_in_threadpool(result_for, ModelName.artst, prepared)
        whisper_result = await run_in_threadpool(result_for, ModelName.whisper, prepared)
        return CompareResponse(duration_seconds=round(prepared.duration_seconds, 3), results=[artst_result, whisper_result])

    return api


app = create_app()
