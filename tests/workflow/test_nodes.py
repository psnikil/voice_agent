from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from voice_agent.schemas import (
    DeepAgentTurnSummary,
    MediaKind,
    SourceAudio,
    SourceType,
    StructuredSummary,
    TranscriptSegment,
    TranscriptionResult,
    WhisperBackend,
)
from voice_agent.workflow.nodes import (
    _is_quit_transcript,
    deep_agent_node,
    live_voice_node,
    summarize_node,
    transcribe_file_node,
    transcribe_node,
)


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


@pytest.mark.parametrize("transcript", ["quit", "QUIT", "q", " Q "])
def test_is_quit_transcript_detects_exit_tokens(transcript: str) -> None:
    assert _is_quit_transcript(transcript) is True


def test_live_voice_node_sets_task_from_transcript() -> None:
    session = Mock()
    session.run = AsyncMock(return_value="summarize my meeting")

    with (
        patch("voice_agent.workflow.nodes.threading.Thread") as thread_cls,
        patch("voice_agent.models.live_whisper.LiveWhisperConfig") as config_cls,
        patch("voice_agent.models.live_whisper.LiveWhisperSession", return_value=session),
        patch("voice_agent.workflow.nodes.asyncio.run", side_effect=lambda coro: "summarize my meeting"),
    ):
        thread_cls.return_value.start = Mock()
        thread_cls.return_value.join = Mock()
        config_cls.from_env.return_value = Mock()
        state = live_voice_node({})

    assert state["task"] == "summarize my meeting"
    assert state["should_exit"] is False


def test_live_voice_node_sets_should_exit_on_quit() -> None:
    with (
        patch("voice_agent.workflow.nodes.threading.Thread") as thread_cls,
        patch("voice_agent.models.live_whisper.LiveWhisperConfig") as config_cls,
        patch("voice_agent.models.live_whisper.LiveWhisperSession"),
        patch("voice_agent.workflow.nodes.asyncio.run", return_value="quit"),
    ):
        thread_cls.return_value.start = Mock()
        thread_cls.return_value.join = Mock()
        config_cls.from_env.return_value = Mock()
        state = live_voice_node({})

    assert state["should_exit"] is True
    assert "task" not in state


def test_deep_agent_node_runs_turn_and_returns_summary() -> None:
    turn_summary = DeepAgentTurnSummary(
        summary="completed",
        key_outcomes=["built feature"],
        artifacts=["src/a.py"],
    )
    with patch(
        "voice_agent.workflow.nodes.run_deep_agent_turn",
        return_value=(turn_summary, "thread-42"),
    ) as run_turn:
        state = deep_agent_node({"task": "build tests"})

    assert state["turn_summary"] == turn_summary
    assert state["deep_agent_thread_id"] == "thread-42"
    run_turn.assert_called_once_with(task="build tests", thread_id=None)


def test_deep_agent_node_skips_when_should_exit() -> None:
    with patch("voice_agent.workflow.nodes.run_deep_agent_turn") as run_turn:
        state = deep_agent_node({"should_exit": True, "task": "ignored"})

    assert state == {}
    run_turn.assert_not_called()


@pytest.mark.parametrize("source_type", [SourceType.YOUTUBE, SourceType.FILE])
def test_transcribe_file_node_uses_shared_transcription_helper(
    tmp_path: Path, source_type: SourceType
) -> None:
    user_input = (
        "https://www.youtube.com/watch?v=demo"
        if source_type == SourceType.YOUTUBE
        else str(tmp_path / "demo.wav")
    )
    source_audio = _source_audio(tmp_path / "normalized.wav", source_type)
    transcription = _transcription(source_audio)
    transcript_path = str(tmp_path / "transcript.txt")

    with patch(
        "voice_agent.utils.transcription.transcribe_source_input",
        return_value=(transcription, transcript_path, source_type),
    ) as transcribe:
        state = transcribe_file_node({"task": user_input})

    transcribe.assert_called_once_with(user_input)
    assert state["turn_summary"].artifacts == [transcript_path]


def test_transcribe_node_aliases_transcribe_file_node() -> None:
    expected = {"task": "demo"}
    with patch("voice_agent.workflow.nodes.transcribe_file_node", return_value=expected) as transcribe:
        state = transcribe_node({"task": "demo input"})

    assert state == expected
    transcribe.assert_called_once_with({"task": "demo input"})


def test_summarize_node_calls_summary_agent() -> None:
    transcript_path = "data/temp/transcript.txt"
    summary = StructuredSummary(summary="short summary", key_points=["k1"])

    with patch("voice_agent.agent.summary_agent.run_summary_agent", return_value=summary) as run_agent:
        state = summarize_node(
            {
                "turn_summary": DeepAgentTurnSummary(
                    summary="x",
                    artifacts=[transcript_path],
                )
            }
        )

    assert state["turn_summary"].summary == "short summary"
    assert state["turn_summary"].key_outcomes == ["k1"]
    run_agent.assert_called_once_with(transcript_path=transcript_path)


def test_summarize_node_raises_without_transcript_path() -> None:
    with pytest.raises(ValueError, match="transcript_path is required"):
        summarize_node({"task": "hello"})
