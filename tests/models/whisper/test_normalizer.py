from __future__ import annotations

from langchain_core.documents import Document

from voice_agent.models.whisper.normalizer import (
    from_faster_whisper_docs,
    from_openai_whisper_local,
    from_python_whisper,
)
from voice_agent.schemas import MediaKind, SourceAudio, SourceType, WhisperBackend


def _source_audio() -> SourceAudio:
    return SourceAudio(
        source_type=SourceType.FILE,
        source_input="demo.wav",
        original_path="/tmp/demo.wav",
        normalized_audio_path="/tmp/demo.wav",
        media_kind=MediaKind.AUDIO,
        did_convert=False,
    )


def test_python_whisper_normalizer_maps_segments() -> None:
    result = from_python_whisper(
        _source_audio(),
        backend=WhisperBackend.PYTHON,
        model_name="base",
        payload={
            "text": "hello world",
            "language": "en",
            "segments": [
                {"start": 0.0, "end": 1.0, "text": "hello"},
                {"start": 1.0, "end": 2.0, "text": "world"},
            ],
        },
    )
    assert result.full_text == "hello world"
    assert len(result.segments) == 2
    assert result.segments[0].text == "hello"


def test_faster_whisper_normalizer_parses_timestamp_metadata() -> None:
    docs = [
        Document(page_content="part one", metadata={"timestamps": "[0.00s -> 1.20s]", "language": "en"}),
        Document(page_content="part two", metadata={"timestamps": "[1.20s -> 2.00s]"}),
    ]
    result = from_faster_whisper_docs(_source_audio(), model_name="base", docs=docs)
    assert result.backend == WhisperBackend.FASTER_WHISPER
    assert result.language == "en"
    assert result.segments[1].start == 1.2


def test_openai_local_normalizer_builds_single_segment() -> None:
    docs = [Document(page_content="full transcript text", metadata={"source": "x"})]
    result = from_openai_whisper_local(_source_audio(), model_name="openai/whisper-base", docs=docs)
    assert result.backend == WhisperBackend.OPENAI_WHISPER_LOCAL
    assert result.full_text == "full transcript text"
    assert len(result.segments) == 1
