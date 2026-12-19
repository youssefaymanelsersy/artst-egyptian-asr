"""Inference implementation for the released fine-tuned ArTST checkpoint."""
from __future__ import annotations

import threading
from contextlib import nullcontext

import numpy as np


class ArTSTEngine:
    """SpeechT5/ArTST inference with the project's established preprocessing and decoding."""

    sample_rate = 16_000
    chunk_seconds = 25

    def __init__(self, model_id: str, device_preference: str, beams: int, max_length: int):
        self.model_id = model_id
        self.device_preference = device_preference
        self.beams = beams
        self.max_length = max_length
        self._lock = threading.Lock()
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import SpeechT5ForSpeechToText, SpeechT5Processor

        if self.device_preference == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.device_preference
        self.torch = torch
        self.processor = SpeechT5Processor.from_pretrained(self.model_id)
        self.model = SpeechT5ForSpeechToText.from_pretrained(self.model_id).to(self.device).eval()
        self._loaded = True

    def transcribe(self, waveform: np.ndarray) -> str:
        self.load()
        chunk_size = self.chunk_seconds * self.sample_rate
        chunks = [waveform[start:start + chunk_size] for start in range(0, len(waveform), chunk_size)]
        chunks = [chunk for chunk in chunks if len(chunk) >= self.sample_rate // 2] or [waveform]

        transcripts: list[str] = []
        # Serializing generation avoids duplicate GPU memory spikes under concurrent requests.
        with self._lock, self.torch.inference_mode():
            autocast = (
                self.torch.autocast("cuda", dtype=self.torch.float16)
                if self.device.startswith("cuda")
                else nullcontext()
            )
            with autocast:
                for chunk in chunks:
                    inputs = self.processor(
                        audio=chunk,
                        sampling_rate=self.sample_rate,
                        return_tensors="pt",
                    ).to(self.device)
                    token_ids = self.model.generate(
                        **inputs,
                        max_length=self.max_length,
                        num_beams=self.beams,
                    )
                    transcripts.append(self.processor.batch_decode(token_ids, skip_special_tokens=True)[0])
        return " ".join(part.strip() for part in transcripts if part.strip()).strip()
