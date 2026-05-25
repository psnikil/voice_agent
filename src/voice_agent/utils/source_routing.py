"""Input classification and preprocessing helpers."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from voice_agent.schemas import SourceAudio, SourceType
from voice_agent.utils.file_processing import process_file_path
from voice_agent.utils.youtube_processing import process_youtube_link


def classify_user_input(user_input: str) -> SourceType:
    """Classify incoming user input as YouTube URL or local file path."""

    normalized_input = user_input.strip()
    if not normalized_input:
        raise ValueError("Input cannot be empty.")

    if _is_youtube_url(normalized_input):
        return SourceType.YOUTUBE

    file_path = Path(normalized_input).expanduser().resolve()
    if file_path.exists() and file_path.is_file():
        return SourceType.FILE

    raise ValueError(
        "Unsupported input. Provide a valid YouTube URL or an existing local file path."
    )


def preprocess_source(user_input: str, source_type: SourceType) -> SourceAudio:
    """Preprocess user input into SourceAudio according to source type."""

    if source_type == SourceType.YOUTUBE:
        return process_youtube_link(user_input)
    if source_type == SourceType.FILE:
        return process_file_path(user_input)
    raise ValueError(f"Unsupported source type: {source_type}")


def _is_youtube_url(candidate: str) -> bool:
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    netloc = parsed.netloc.lower()
    return "youtube.com" in netloc or "youtu.be" in netloc
