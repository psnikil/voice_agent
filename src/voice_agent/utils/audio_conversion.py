from __future__ import annotations

import mimetypes
from pathlib import Path
import shutil
import subprocess

from voice_agent.schemas.source_audio import MediaKind

WHISPER_COMPATIBLE_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".webm",
}

AUDIO_EXTENSIONS_REQUIRING_CONVERSION = {
    ".aac",
    ".aiff",
    ".alac",
    ".flac",
    ".mka",
    ".ogg",
    ".opus",
    ".wma",
}

VIDEO_EXTENSIONS = {
    ".3gp",
    ".avi",
    ".flv",
    ".m2ts",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp2",
    ".mpg",
    ".mts",
    ".ts",
    ".wmv",
}

WHISPER_TARGET_EXTENSION = ".wav"
WHISPER_TARGET_CODEC = "pcm_s16le"
WHISPER_TARGET_CHANNELS = "1"
WHISPER_TARGET_SAMPLE_RATE = "16000"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
TEMP_AUDIO_DIRECTORY = PROJECT_ROOT / "data" / "temp"


def _build_whisper_output_path(
    source_path: str | Path,
    output_directory: str | Path | None = None,
) -> Path:
    source = Path(source_path)
    target_directory = Path(output_directory) if output_directory else TEMP_AUDIO_DIRECTORY
    target_directory.mkdir(parents=True, exist_ok=True)
    return target_directory / f"{source.stem}_whisper{WHISPER_TARGET_EXTENSION}"


def _ensure_ffmpeg_available() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required but was not found in PATH.")


def is_whisper_compatible_audio(file_path: str | Path) -> bool:
    return Path(file_path).suffix.lower() in WHISPER_COMPATIBLE_EXTENSIONS


def detect_media_kind(file_path: str | Path) -> MediaKind:
    path = Path(file_path)
    mime_type, _ = mimetypes.guess_type(path.name)
    suffix = path.suffix.lower()

    if suffix in VIDEO_EXTENSIONS or (mime_type and mime_type.startswith("video/")):
        return MediaKind.VIDEO

    if (
        suffix in WHISPER_COMPATIBLE_EXTENSIONS
        or suffix in AUDIO_EXTENSIONS_REQUIRING_CONVERSION
        or (mime_type and mime_type.startswith("audio/"))
    ):
        return MediaKind.AUDIO

    raise ValueError(f"Unsupported media format for file: {file_path}")


def convert_media_to_whisper_audio(
    source_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    source = Path(source_path)
    target = Path(output_path) if output_path else _build_whisper_output_path(source)
    _ensure_ffmpeg_available()

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-acodec",
        WHISPER_TARGET_CODEC,
        "-ac",
        WHISPER_TARGET_CHANNELS,
        "-ar",
        WHISPER_TARGET_SAMPLE_RATE,
        str(target),
    ]

    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        error_output = exc.stderr.strip() or "No ffmpeg stderr output."
        raise RuntimeError(f"ffmpeg conversion failed: {error_output}") from exc

    return target


def normalize_media_for_whisper(
    source_path: str | Path,
    output_directory: str | Path | None = None,
) -> tuple[Path, bool, MediaKind]:
    source = Path(source_path)
    media_kind = detect_media_kind(source)

    if media_kind is MediaKind.AUDIO and is_whisper_compatible_audio(source):
        return source, False, media_kind

    output_path = _build_whisper_output_path(source, output_directory)
    converted_path = convert_media_to_whisper_audio(source, output_path)
    return converted_path, True, media_kind
