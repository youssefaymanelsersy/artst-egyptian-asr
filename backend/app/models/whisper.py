"""Inference implementation for the fine-tuned Egyptian Arabic Whisper checkpoint."""
from __future__ import annotations

import threading

import numpy as np


class WhisperEngine:
    """Whisper inference using the checkpoint stored in the mounted Modal Volume."""

    sample_rate = 16_000

    def __init__(self, model_id: str | None, device_preference: str = "auto", beams: int = 4):
        self.model_id = model_id
        self.device_preference = device_preference
        self.beams = beams
        self._lock = threading.Lock()
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        if not self.model_id:
            raise RuntimeError("WHISPER_MODEL_ID is not configured.")

        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if self.device_preference == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.device_preference

        self.torch = torch
        self.processor = WhisperProcessor.from_pretrained(self.model_id)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            local_files_only=True,
        ).to(self.device).eval()
        self._loaded = True

    def transcribe(self, waveform: np.ndarray) -> str:
        self.load()
        with self._lock, self.torch.inference_mode():
            inputs = self.processor(
                audio=waveform,
                sampling_rate=self.sample_rate,
                return_tensors="pt",
            )
            inputs = inputs.to(self.device)
            if self.device.startswith("cuda"):
                inputs = inputs.to(dtype=self.torch.float16)
            predicted_ids = self.model.generate(
                **inputs,
                language="arabic",
                task="transcribe",
                num_beams=self.beams,
            )
            return self.processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True,
            )[0].strip()
