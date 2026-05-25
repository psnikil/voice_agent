from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from voice_agent.schemas import (
    MediaKind,
    SourceAudio,
    SourceType,
    StructuredSummary,
    TranscriptSegment,
    TranscriptionResult,
    WhisperBackend,
)
from voice_agent.workflow.nodes import summarize_node, transcribe_node


def _source_audio(path: Path, source_type: SourceType) -> SourceAudio:
    return SourceAudio(
        source_type=source_type,
        source_input=str(path),
        original_path=str(path),
        normalized_audio_path=str(path),
        media_kind=MediaKind.AUDIO,
        did_convert=False,
        metadata={"origin": source_type.value},
    )


def _transcription(source_audio: SourceAudio) -> TranscriptionResult:
    return TranscriptionResult(
        source=source_audio,
        backend=WhisperBackend.PYTHON,
        model_name="mock",
        full_text="hello from transcript",
        segments=[TranscriptSegment(start=0, end=1, text="hello from transcript")],
    )


@pytest.mark.parametrize("source_type", [SourceType.YOUTUBE, SourceType.FILE])
def test_transcribe_node_routes_preprocesses_and_saves(
    tmp_path: Path, source_type: SourceType
) -> None:
    user_input = (
        "https://www.youtube.com/watch?v=demo"
        if source_type == SourceType.YOUTUBE
        else str(tmp_path / "demo.wav")
    )
    source_audio = _source_audio(tmp_path / "normalized.wav", source_type)
    transcription = _transcription(source_audio)
    transcript_path = tmp_path / "transcript.txt"

    with (
        patch("voice_agent.workflow.nodes.classify_user_input", return_value=source_type) as classify,
        patch("voice_agent.workflow.nodes.preprocess_source", return_value=source_audio) as preprocess,
        patch("voice_agent.workflow.nodes.WhisperTranscriptionService") as service_cls,
        patch("voice_agent.workflow.nodes.save_transcript_text", return_value=transcript_path) as save_text,
    ):
        service_instance = service_cls.return_value
        service_instance.transcribe.return_value = transcription
        state = transcribe_node({"user_input": user_input})

    assert state["source_type"] == source_type
    assert state["transcription"] == transcription
    assert state["transcript_path"] == str(transcript_path)
    classify.assert_called_once_with(user_input)
    preprocess.assert_called_once_with(user_input, source_type)
    service_instance.transcribe.assert_called_once_with(source_audio)
    save_text.assert_called_once_with(
        text=transcription.full_text,
        source_type=source_type,
        source_input=user_input,
        metadata=source_audio.metadata,
    )


def test_summarize_node_calls_summary_agent() -> None:
    transcript_path = "data/temp/transcript.txt"
    summary = StructuredSummary(summary="short summary", key_points=["k1"])

    with patch("voice_agent.workflow.nodes.run_summary_agent", return_value=summary) as run_agent:
        state = summarize_node({"transcript_path": transcript_path})

    assert state == {"summary": summary}
    run_agent.assert_called_once_with(transcript_path=transcript_path)


def test_summarize_node_raises_without_transcript_path() -> None:
    with pytest.raises(ValueError, match="transcript_path is required"):
        summarize_node({"user_input": "hello"})
