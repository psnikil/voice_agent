from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from voice_agent.models.whisper.config import WhisperSettings
from voice_agent.models.whisper.service import WhisperTranscriptionService
from voice_agent.schemas import (
    MediaKind,
    SourceAudio,
    SourceType,
    TranscriptSegment,
    TranscriptionResult,
    WhisperBackend,
)


def _source_audio(tmp_path: Path) -> SourceAudio:
    audio_path = tmp_path / "demo.wav"
    audio_path.write_bytes(b"RIFF")
    return SourceAudio(
        source_type=SourceType.FILE,
        source_input=str(audio_path),
        original_path=str(audio_path),
        normalized_audio_path=str(audio_path),
        media_kind=MediaKind.AUDIO,
        did_convert=False,
    )


def _result(source_audio: SourceAudio, backend: WhisperBackend) -> TranscriptionResult:
    return TranscriptionResult(
        source=source_audio,
        backend=backend,
        model_name="mock",
        full_text="hello",
        segments=[TranscriptSegment(start=0, end=1, text="hello")],
    )


def test_service_uses_backend_override(tmp_path: Path) -> None:
    source = _source_audio(tmp_path)
    settings = WhisperSettings(WHISPER_BACKEND="python")
    service = WhisperTranscriptionService(
        settings=settings,
        backend_override=WhisperBackend.FASTER_WHISPER,
    )

    with patch("voice_agent.models.whisper.service.FasterWhisperParserBackend") as backend_cls:
        backend_instance = backend_cls.return_value
        backend_instance.transcribe.return_value = _result(source, WhisperBackend.FASTER_WHISPER)
        result = service.transcribe(source)

    assert result.backend == WhisperBackend.FASTER_WHISPER
    backend_instance.transcribe.assert_called_once()


def test_service_fallbacks_to_python_backend(tmp_path: Path) -> None:
    source = _source_audio(tmp_path)
    settings = WhisperSettings(WHISPER_BACKEND="faster_whisper")
    service = WhisperTranscriptionService(settings=settings)

    with (
        patch("voice_agent.models.whisper.service.FasterWhisperParserBackend") as faster_cls,
        patch("voice_agent.models.whisper.service.PythonWhisperBackend") as python_cls,
    ):
        faster_instance = faster_cls.return_value
        python_instance = python_cls.return_value
        faster_instance.transcribe.side_effect = ImportError("missing")
        python_instance.transcribe.return_value = _result(source, WhisperBackend.PYTHON)
        result = service.transcribe(source)

    assert result.backend == WhisperBackend.PYTHON
    python_instance.transcribe.assert_called_once()


def test_service_raises_when_audio_missing(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.wav"
    source = SourceAudio(
        source_type=SourceType.FILE,
        source_input=str(missing_path),
        original_path=str(missing_path),
        normalized_audio_path=str(missing_path),
        media_kind=MediaKind.AUDIO,
        did_convert=False,
    )
    service = WhisperTranscriptionService(settings=WhisperSettings(WHISPER_BACKEND="python"))
    with pytest.raises(FileNotFoundError):
        service.transcribe(source)
