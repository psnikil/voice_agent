"""Cleanup helpers for workflow temporary artifacts under data/temp."""

from __future__ import annotations

import shutil
from pathlib import Path

from voice_agent.schemas import SourceAudio, SourceType
from voice_agent.utils.audio_conversion import TEMP_AUDIO_DIRECTORY


def cleanup_workflow_temp_files(
    *,
    source_audio: SourceAudio | None = None,
    transcript_path: str | None = None,
) -> list[str]:
    """Delete temporary workflow artifacts created under data/temp."""

    temp_root = TEMP_AUDIO_DIRECTORY.resolve()
    files_to_delete: set[Path] = set()
    dirs_to_delete: set[Path] = set()

    if transcript_path:
        transcript_file = Path(transcript_path).expanduser().resolve()
        if _is_under_temp(temp_root, transcript_file) and transcript_file.is_file():
            files_to_delete.add(transcript_file)

    if source_audio is not None:
        original = Path(source_audio.original_path).expanduser().resolve()
        normalized = Path(source_audio.normalized_audio_path).expanduser().resolve()

        if source_audio.source_type == SourceType.YOUTUBE:
            workspace_dir = _youtube_workspace_dir(temp_root, original, normalized)
            if workspace_dir is not None:
                dirs_to_delete.add(workspace_dir)
        else:
            if _is_under_temp(temp_root, normalized) and normalized.is_file():
                files_to_delete.add(normalized)
            if (
                _is_under_temp(temp_root, original)
                and original.is_file()
                and original != normalized
            ):
                files_to_delete.add(original)

    deleted_paths: list[str] = []
    for file_path in sorted(files_to_delete):
        if file_path in dirs_to_delete:
            continue
        if file_path.exists():
            file_path.unlink()
            deleted_paths.append(str(file_path))

    for directory in sorted(dirs_to_delete, key=lambda path: len(path.parts), reverse=True):
        if directory.exists():
            shutil.rmtree(directory)
            deleted_paths.append(str(directory))

    return deleted_paths


def _is_under_temp(temp_root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(temp_root)
    except ValueError:
        return False
    return True


def _youtube_workspace_dir(
    temp_root: Path,
    original: Path,
    normalized: Path,
) -> Path | None:
    for candidate in (original, normalized):
        workspace = _workspace_from_path(temp_root, candidate)
        if workspace is not None:
            return workspace
    return None


def _workspace_from_path(temp_root: Path, path: Path) -> Path | None:
    if not _is_under_temp(temp_root, path):
        return None
    relative = path.relative_to(temp_root)
    if not relative.parts:
        return None
    workspace_name = relative.parts[0]
    if not workspace_name.startswith("youtube_"):
        return None
    return temp_root / workspace_name
