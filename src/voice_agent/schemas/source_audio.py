"""Shared schema for normalized source-audio outputs."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SourceType(StrEnum):
    YOUTUBE = "youtube"
    FILE = "file"


class WorkflowSource(StrEnum):
    LIVE_VOICE = "live_voice"
    LOCAL_FILE = "local_file"


class MediaKind(StrEnum):
    AUDIO = "audio"
    VIDEO = "video"


class WhisperBackend(StrEnum):
    AUTO = "auto"
    PYTHON = "python"
    FASTER_WHISPER = "faster_whisper"
    OPENAI_WHISPER_LOCAL = "openai_whisper_local"


class SourceAudio(BaseModel):
    """Canonical payload returned by source preprocessing utilities."""

    model_config = ConfigDict(extra="forbid")

    source_type: SourceType
    source_input: str
    original_path: str
    normalized_audio_path: str
    media_kind: MediaKind
    mime_type: str | None = None
    extension: str | None = None
    did_convert: bool
    metadata: dict[str, Any] | None = None


class TranscriptSegment(BaseModel):
    """A single transcript segment with optional confidence."""

    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    confidence: float | None = Field(default=None, ge=0, le=1)


class TranscriptionResult(BaseModel):
    """Unified output from any Whisper backend implementation."""

    model_config = ConfigDict(extra="forbid")

    source: SourceAudio
    backend: WhisperBackend
    model_name: str
    language: str | None = None
    full_text: str
    segments: list[TranscriptSegment]
    metadata: dict[str, Any] | None = None
