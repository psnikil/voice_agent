from __future__ import annotations

import mimetypes
from pathlib import Path

from voice_agent.schemas.source_audio import SourceAudio, SourceType
from voice_agent.utils.audio_conversion import TEMP_AUDIO_DIRECTORY, normalize_media_for_whisper


def process_file_path(file_path: str) -> SourceAudio:
    source = Path(file_path).expanduser().resolve()

    if not source.exists():
        raise FileNotFoundError(f"Input file not found: {source}")
    if not source.is_file():
        raise ValueError(f"Input path is not a file: {source}")

    TEMP_AUDIO_DIRECTORY.mkdir(parents=True, exist_ok=True)
    normalized_audio_path, did_convert, media_kind = normalize_media_for_whisper(
        source,
        output_directory=TEMP_AUDIO_DIRECTORY,
    )
    mime_type, _ = mimetypes.guess_type(source.name)

    return SourceAudio(
        source_type=SourceType.FILE,
        source_input=file_path,
        original_path=str(source),
        normalized_audio_path=str(normalized_audio_path),
        media_kind=media_kind,
        mime_type=mime_type,
        extension=source.suffix.lower() or None,
        did_convert=did_convert,
        metadata={
            "normalized_extension": normalized_audio_path.suffix.lower() or None,
        },
    )
