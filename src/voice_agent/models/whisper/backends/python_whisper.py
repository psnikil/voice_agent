"""Python whisper module backend implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from voice_agent.models.whisper.config import WhisperSettings
from voice_agent.models.whisper.normalizer import from_python_whisper
from voice_agent.schemas import SourceAudio, TranscriptionResult, WhisperBackend


class PythonWhisperBackend:
    """Transcribe audio using python `whisper` package."""

    backend = WhisperBackend.PYTHON

    def __init__(self, settings: WhisperSettings) -> None:
        self._settings = settings
        self._model: Any | None = None

    def transcribe(self, source_audio: SourceAudio) -> TranscriptionResult:
        input_path = Path(source_audio.normalized_audio_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Normalized audio path does not exist: {input_path}")

        model = self._load_model()
        options: dict[str, Any] = {}
        if self._settings.whisper_language:
            options["language"] = self._settings.whisper_language

        payload = model.transcribe(str(input_path), **options)
        return from_python_whisper(
            source_audio,
            backend=self.backend,
            model_name=self._settings.whisper_model,
            payload=payload,
        )

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            import whisper
        except ImportError as exc:
            raise ImportError("openai-whisper package is required for python backend.") from exc

        self._model = whisper.load_model(self._settings.whisper_model, device=self._settings.whisper_device)
        return self._model

    def release_vram(self) -> list[str]:
        """Drop the loaded whisper model and return GPU memory to the allocator."""

        if self._model is None:
            return []

        model = self._model
        self._model = None

        try:
            import torch

            if hasattr(model, "to") and torch.cuda.is_available():
                model.to("cpu")
        except ImportError:
            pass

        del model
        return ["whisper_python_model_released"]
