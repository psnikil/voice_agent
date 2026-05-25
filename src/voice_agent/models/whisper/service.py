"""Facade for selecting and executing whisper transcription backend."""

from __future__ import annotations

from pathlib import Path

from voice_agent.models.whisper.backends import (
    FasterWhisperParserBackend,
    OpenAIWhisperLocalParserBackend,
    PythonWhisperBackend,
)
from voice_agent.models.whisper.base import WhisperBackendProtocol
from voice_agent.models.whisper.config import WhisperSettings
from voice_agent.models.whisper.memory import register_backend
from voice_agent.schemas import SourceAudio, TranscriptionResult, WhisperBackend


class WhisperTranscriptionService:
    """Resolves backend preference and returns a unified transcript schema."""

    def __init__(
        self,
        *,
        settings: WhisperSettings | None = None,
        backend_override: WhisperBackend | None = None,
        allow_fallback: bool = True,
    ) -> None:
        self.settings = settings or WhisperSettings()
        self.backend_override = backend_override
        self.allow_fallback = allow_fallback

    def transcribe(self, source_audio: SourceAudio) -> TranscriptionResult:
        path = Path(source_audio.normalized_audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Normalized audio path does not exist: {path}")

        preferred = self.backend_override or self.settings.whisper_backend
        resolved = self._resolve_backend(preferred)
        backend = self._build_backend(resolved)
        register_backend(backend)
        try:
            return backend.transcribe(source_audio)
        except (ImportError, RuntimeError):
            if resolved == WhisperBackend.PYTHON or not self.allow_fallback:
                raise
            fallback_backend = self._build_backend(WhisperBackend.PYTHON)
            register_backend(fallback_backend)
            return fallback_backend.transcribe(source_audio)

    def _resolve_backend(self, preferred: WhisperBackend) -> WhisperBackend:
        if preferred != WhisperBackend.AUTO:
            return preferred
        if _module_available("faster_whisper"):
            return WhisperBackend.FASTER_WHISPER
        return WhisperBackend.PYTHON

    def _build_backend(self, backend: WhisperBackend) -> WhisperBackendProtocol:
        if backend == WhisperBackend.PYTHON:
            return PythonWhisperBackend(self.settings)
        if backend == WhisperBackend.FASTER_WHISPER:
            return FasterWhisperParserBackend(self.settings)
        if backend == WhisperBackend.OPENAI_WHISPER_LOCAL:
            return OpenAIWhisperLocalParserBackend(self.settings)
        raise ValueError(f"Unsupported backend: {backend}")


def _module_available(module_name: str) -> bool:
    try:
        __import__(module_name)
    except ImportError:
        return False
    return True
