"""Shared schema for normalized source-audio outputs."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict


class SourceType(StrEnum):
    YOUTUBE = "youtube"
    FILE = "file"


class MediaKind(StrEnum):
    AUDIO = "audio"
    VIDEO = "video"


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
