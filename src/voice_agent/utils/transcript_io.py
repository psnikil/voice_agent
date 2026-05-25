"""Helpers for generating and persisting transcript text files."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

from voice_agent.schemas import SourceType
from voice_agent.utils.audio_conversion import TEMP_AUDIO_DIRECTORY


def transcript_path_for(
    *,
    source_type: SourceType,
    source_input: str,
    metadata: Mapping[str, Any] | None = None,
    output_directory: str | Path | None = None,
) -> Path:
    """Build a deterministic transcript path for a given source input."""

    target_directory = Path(output_directory) if output_directory else TEMP_AUDIO_DIRECTORY
    target_directory.mkdir(parents=True, exist_ok=True)
    stable_id = _stable_source_id(source_type=source_type, source_input=source_input, metadata=metadata)
    filename = f"{source_type.value}_{stable_id}_transcript.txt"
    return target_directory / filename


def save_transcript_text(
    *,
    text: str,
    source_type: SourceType,
    source_input: str,
    metadata: Mapping[str, Any] | None = None,
    output_directory: str | Path | None = None,
) -> Path:
    """Persist transcript text to a deterministic file path and return that path."""

    transcript_path = transcript_path_for(
        source_type=source_type,
        source_input=source_input,
        metadata=metadata,
        output_directory=output_directory,
    )
    transcript_path.write_text(text.strip(), encoding="utf-8")
    return transcript_path


def _stable_source_id(
    *,
    source_type: SourceType,
    source_input: str,
    metadata: Mapping[str, Any] | None,
) -> str:
    if source_type == SourceType.YOUTUBE:
        metadata_video_id = metadata.get("id") if metadata else None
        if isinstance(metadata_video_id, str) and metadata_video_id.strip():
            return metadata_video_id.strip()
        parsed_video_id = _youtube_video_id(source_input)
        if parsed_video_id:
            return parsed_video_id

    digest = hashlib.sha256(source_input.strip().encode("utf-8")).hexdigest()
    return digest[:16]


def _youtube_video_id(source_input: str) -> str | None:
    parsed = urlparse(source_input.strip())
    if not parsed.netloc:
        return None

    query_video_id = parse_qs(parsed.query).get("v")
    if query_video_id and query_video_id[0]:
        return query_video_id[0]

    if parsed.netloc.endswith("youtu.be"):
        path_parts = [part for part in parsed.path.split("/") if part]
        if path_parts:
            return path_parts[0]
    return None
