from __future__ import annotations

from pathlib import Path

from voice_agent.schemas import MediaKind, SourceAudio, SourceType
from voice_agent.utils.temp_cleanup import cleanup_workflow_temp_files


def _source_audio(
    *,
    source_type: SourceType,
    original_path: Path,
    normalized_path: Path,
) -> SourceAudio:
    return SourceAudio(
        source_type=source_type,
        source_input=str(original_path),
        original_path=str(original_path),
        normalized_audio_path=str(normalized_path),
        media_kind=MediaKind.AUDIO,
        did_convert=original_path != normalized_path,
    )


def test_cleanup_removes_youtube_workspace_and_transcript(tmp_path: Path) -> None:
    temp_root = tmp_path / "data" / "temp"
    workspace = temp_root / "youtube_abc123"
    workspace.mkdir(parents=True)
    original = workspace / "download.m4a"
    normalized = workspace / "download_whisper.wav"
    original.write_bytes(b"a")
    normalized.write_bytes(b"b")
    transcript = temp_root / "youtube_demo_transcript.txt"
    transcript.write_text("hello", encoding="utf-8")

    source_audio = _source_audio(
        source_type=SourceType.YOUTUBE,
        original_path=original,
        normalized_path=normalized,
    )

    with _patch_temp_root(temp_root):
        deleted = cleanup_workflow_temp_files(
            source_audio=source_audio,
            transcript_path=str(transcript),
        )

    assert not workspace.exists()
    assert not transcript.exists()
    assert str(transcript) in deleted
    assert str(workspace) in deleted


def test_cleanup_removes_file_normalized_audio_and_transcript(tmp_path: Path) -> None:
    temp_root = tmp_path / "data" / "temp"
    temp_root.mkdir(parents=True)
    user_file = tmp_path / "outside" / "clip.mp4"
    user_file.parent.mkdir(parents=True)
    user_file.write_bytes(b"video")
    normalized = temp_root / "clip_whisper.wav"
    normalized.write_bytes(b"audio")
    transcript = temp_root / "file_demo_transcript.txt"
    transcript.write_text("hello", encoding="utf-8")

    source_audio = _source_audio(
        source_type=SourceType.FILE,
        original_path=user_file,
        normalized_path=normalized,
    )

    with _patch_temp_root(temp_root):
        deleted = cleanup_workflow_temp_files(
            source_audio=source_audio,
            transcript_path=str(transcript),
        )

    assert user_file.exists()
    assert not normalized.exists()
    assert not transcript.exists()
    assert str(normalized) in deleted
    assert str(transcript) in deleted


def test_cleanup_skips_paths_outside_temp_root(tmp_path: Path) -> None:
    outside_transcript = tmp_path / "outside_transcript.txt"
    outside_transcript.write_text("keep", encoding="utf-8")

    with _patch_temp_root(tmp_path / "data" / "temp"):
        deleted = cleanup_workflow_temp_files(transcript_path=str(outside_transcript))

    assert outside_transcript.exists()
    assert deleted == []


class _patch_temp_root:
    def __init__(self, temp_root: Path) -> None:
        self.temp_root = temp_root

    def __enter__(self) -> None:
        import voice_agent.utils.temp_cleanup as cleanup_module

        self.module = cleanup_module
        self.original = cleanup_module.TEMP_AUDIO_DIRECTORY
        cleanup_module.TEMP_AUDIO_DIRECTORY = self.temp_root
        return None

    def __exit__(self, *args: object) -> None:
        self.module.TEMP_AUDIO_DIRECTORY = self.original
