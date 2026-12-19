"""Reserved integration boundary for the teammate's final Whisper checkpoint.

Do not add generic Whisper loading here: the teammate must supply the exact checkpoint,
processor, language/task prompts, preprocessing, and decoding settings first.
"""
from __future__ import annotations

from ..errors import ModelUnavailableError


class WhisperEngine:
    def __init__(self, model_id: str | None):
        self.model_id = model_id

    def load(self) -> None:
        raise ModelUnavailableError(
            "Whisper is configured but its final inference contract has not been integrated yet."
        )
