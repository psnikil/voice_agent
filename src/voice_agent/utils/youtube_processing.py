from __future__ import annotations

import hashlib
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from langchain_community.document_loaders.blob_loaders.youtube_audio import YoutubeAudioLoader

from voice_agent.schemas.source_audio import SourceAudio, SourceType
from voice_agent.utils.audio_conversion import TEMP_AUDIO_DIRECTORY, normalize_media_for_whisper


def process_youtube_link(youtube_link: str) -> SourceAudio:
    """Download and normalize YouTube media into Whisper-compatible audio."""
    link = _validate_youtube_link(youtube_link)
    download_dir = _youtube_download_dir(link)
    download_dir.mkdir(parents=True, exist_ok=True)

    try:
        original_path, loader_metadata = _download_youtube_audio(link, download_dir)
        normalized_audio_path, did_convert, media_kind = normalize_media_for_whisper(
            original_path,
            output_directory=download_dir,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to preprocess YouTube source: {link}") from exc

    metadata = _build_metadata(link=link, loader_metadata=loader_metadata)
    mime_type, _ = mimetypes.guess_type(original_path.name)

    return SourceAudio(
        source_type=SourceType.YOUTUBE,
        source_input=link,
        original_path=str(original_path),
        normalized_audio_path=str(normalized_audio_path),
        media_kind=media_kind,
        mime_type=mime_type,
        extension=original_path.suffix.lower() or None,
        did_convert=did_convert,
        metadata=metadata,
    )


def _youtube_download_dir(youtube_link: str) -> Path:
    link_hash = hashlib.sha256(youtube_link.encode("utf-8")).hexdigest()[:16]
    base_temp = TEMP_AUDIO_DIRECTORY
    base_temp.mkdir(parents=True, exist_ok=True)
    return base_temp / f"youtube_{link_hash}"


def _validate_youtube_link(youtube_link: str) -> str:
    link = youtube_link.strip()
    if not link:
        raise ValueError("YouTube link cannot be empty.")

    parsed = urlparse(link)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid YouTube URL: {youtube_link!r}")
    return link


def _download_youtube_audio(
    youtube_link: str,
    download_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    try:
        loader = YoutubeAudioLoader([youtube_link], str(download_dir))
        blobs = list(loader.yield_blobs())
    except Exception as exc:
        raise RuntimeError("Failed to download audio from YouTube.") from exc

    if not blobs:
        raise RuntimeError("YoutubeAudioLoader did not produce any audio blobs.")

    first_blob = blobs[0]
    metadata = dict(getattr(first_blob, "metadata", {}) or {})

    blob_path = getattr(first_blob, "path", None)
    if blob_path:
        candidate = Path(blob_path).expanduser().resolve()
        if candidate.exists():
            return candidate, metadata

    downloaded_files = sorted(download_dir.glob("*"), key=lambda entry: entry.stat().st_mtime)
    if downloaded_files:
        return downloaded_files[-1].resolve(), metadata

    raise RuntimeError("Audio download succeeded but no file was found on disk.")


def _build_metadata(link: str, loader_metadata: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {"url": link}

    title = (
        loader_metadata.get("title")
        or loader_metadata.get("video_title")
        or loader_metadata.get("name")
    )
    if isinstance(title, str) and title.strip():
        metadata["title"] = title.strip()

    for key in ("channel", "uploader", "duration", "thumbnail", "id"):
        value = loader_metadata.get(key)
        if value is not None:
            metadata[key] = value

    return metadata


