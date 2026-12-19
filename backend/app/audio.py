"""Safe upload persistence and audio decoding for inference requests."""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from fastapi import UploadFile

from .errors import AudioValidationError

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
READ_CHUNK_BYTES = 1024 * 1024
ALLOWED_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"}


@dataclass(frozen=True)
class PreparedAudio:
    waveform: np.ndarray
    duration_seconds: float


def load_audio(path: Path) -> np.ndarray:
    """Decode a local audio file to a mono 16 kHz float32 waveform."""
    try:
        waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if sample_rate != SAMPLE_RATE:
            waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    except Exception:
        # Use FFmpeg directly for browser recordings such as WebM/Opus.
        try:
            decoded = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                    "-f", "f32le", "-acodec", "pcm_f32le",
                    "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1",
                ],
                check=True,
                capture_output=True,
                timeout=120,
            )
        except subprocess.CalledProcessError as error:
            logger.error(
                "FFmpeg could not decode the uploaded audio: %s",
                error.stderr.decode("utf-8", errors="replace")[-2000:],
            )
            raise
        waveform = np.frombuffer(decoded.stdout, dtype=np.float32)
    if waveform.size == 0:
        raise AudioValidationError("The uploaded audio contains no samples.")
    return np.asarray(waveform, dtype=np.float32)


async def prepare_upload(upload: UploadFile, *, max_upload_mb: int, max_audio_seconds: int) -> PreparedAudio:
    """Bound upload size, decode it, and remove the temporary file before returning."""
    suffix = Path(upload.filename or "audio.wav").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise AudioValidationError("Unsupported audio format. Use WAV, MP3, FLAC, OGG, M4A, or WebM.")

    size_limit = max_upload_mb * 1024 * 1024
    saved_bytes = 0
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
            temporary_path = Path(temporary_file.name)
            while chunk := await upload.read(READ_CHUNK_BYTES):
                saved_bytes += len(chunk)
                if saved_bytes > size_limit:
                    raise AudioValidationError(f"Audio exceeds the {max_upload_mb} MB upload limit.")
                temporary_file.write(chunk)

        if saved_bytes == 0:
            raise AudioValidationError("The uploaded file is empty.")
        waveform = load_audio(temporary_path)
        duration_seconds = len(waveform) / SAMPLE_RATE
        if duration_seconds > max_audio_seconds:
            raise AudioValidationError(
                f"Audio is {duration_seconds:.1f} seconds; the limit is {max_audio_seconds} seconds."
            )
        return PreparedAudio(waveform=waveform, duration_seconds=duration_seconds)
    except AudioValidationError:
        raise
    except Exception as error:
        logger.exception(
            "Audio upload decoding failed (filename=%r, content_type=%r, bytes=%d)",
            upload.filename,
            upload.content_type,
            saved_bytes,
        )
        raise AudioValidationError("Could not decode this audio file.") from error
    finally:
        await upload.close()
        if temporary_path is not None:
            try:
                os.remove(temporary_path)
            except FileNotFoundError:
                pass
