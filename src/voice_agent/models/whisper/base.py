"""Backend protocol for whisper transcription implementations."""

from __future__ import annotations

from typing import Protocol

from voice_agent.schemas import SourceAudio, TranscriptionResult, WhisperBackend


class WhisperBackendProtocol(Protocol):
    """Contract implemented by every whisper backend adapter."""

    backend: WhisperBackend

    def transcribe(self, source_audio: SourceAudio) -> TranscriptionResult:
        """Transcribe a normalized audio source into unified schema."""
