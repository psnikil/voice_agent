from __future__ import annotations

from unittest.mock import Mock, patch

import pytest

from voice_agent.schemas import WorkflowSource
from voice_agent.workflow.graph import build_graph, invoke_workflow


def test_build_graph_routes_local_file_through_transcribe_and_summarize() -> None:
    calls: list[str] = []

    def fake_router(state: dict[str, str]) -> dict[str, WorkflowSource]:
        calls.append("router")
        assert state["source"] == WorkflowSource.LOCAL_FILE
        return {"source": WorkflowSource.LOCAL_FILE}

    def fake_transcribe_file(state: dict[str, str]) -> dict[str, str]:
        calls.append("transcribe_file")
        assert state["user_input"] == "meeting notes"
        return {"transcript_path": "data/temp/meeting.txt"}

    def fake_summarize(state: dict[str, str]) -> dict[str, dict[str, str]]:
        calls.append("summarize")
        assert state["transcript_path"] == "data/temp/meeting.txt"
        return {"summary": {"summary": "done"}}

    with (
        patch("voice_agent.workflow.graph.router_node", side_effect=fake_router) as router,
        patch(
            "voice_agent.workflow.graph.transcribe_file_node", side_effect=fake_transcribe_file
        ) as transcribe_file,
        patch("voice_agent.workflow.graph.summarize_node", side_effect=fake_summarize) as summarize,
        patch("voice_agent.workflow.graph.live_voice_node") as live_voice,
    ):
        graph = build_graph()
        result = graph.invoke(
            {
                "user_input": "meeting notes",
                "source": WorkflowSource.LOCAL_FILE,
            }
        )

    assert calls == ["router", "transcribe_file", "summarize"]
    assert result["transcript_path"] == "data/temp/meeting.txt"
    assert result["summary"] == {"summary": "done"}
    router.assert_called_once()
    transcribe_file.assert_called_once()
    summarize.assert_called_once()
    live_voice.assert_not_called()


def test_build_graph_routes_live_voice_and_skips_summarize() -> None:
    calls: list[str] = []

    def fake_router(state: dict[str, str]) -> dict[str, WorkflowSource]:
        calls.append("router")
        assert state["source"] == WorkflowSource.LIVE_VOICE
        return {"source": WorkflowSource.LIVE_VOICE}

    def fake_live_voice(state: dict[str, str]) -> dict[str, str]:
        calls.append("live_voice")
        return {"live_transcript": "hello live"}

    with (
        patch("voice_agent.workflow.graph.router_node", side_effect=fake_router) as router,
        patch("voice_agent.workflow.graph.live_voice_node", side_effect=fake_live_voice) as live_voice,
        patch("voice_agent.workflow.graph.transcribe_file_node") as transcribe_file,
        patch("voice_agent.workflow.graph.summarize_node") as summarize,
    ):
        graph = build_graph()
        result = graph.invoke({"source": WorkflowSource.LIVE_VOICE})

    assert calls == ["router", "live_voice"]
    assert result["live_transcript"] == "hello live"
    router.assert_called_once()
    live_voice.assert_called_once()
    transcribe_file.assert_not_called()
    summarize.assert_not_called()


def test_invoke_workflow_trims_input_and_calls_graph() -> None:
    graph = Mock()
    graph.invoke.return_value = {"summary": {"summary": "ok"}}

    with patch("voice_agent.workflow.graph.build_graph", return_value=graph) as build:
        result = invoke_workflow("  hello world  \n")

    assert result == {"summary": {"summary": "ok"}}
    build.assert_called_once_with()
    graph.invoke.assert_called_once_with(
        {
            "user_input": "hello world",
            "source": WorkflowSource.LOCAL_FILE,
            "stop_key": None,
        }
    )


def test_invoke_workflow_live_voice_allows_empty_input() -> None:
    graph = Mock()
    graph.invoke.return_value = {"live_transcript": "ready"}

    with patch("voice_agent.workflow.graph.build_graph", return_value=graph):
        result = invoke_workflow("", source=WorkflowSource.LIVE_VOICE, stop_key="q")

    assert result == {"live_transcript": "ready"}
    graph.invoke.assert_called_once_with(
        {
            "user_input": "",
            "source": WorkflowSource.LIVE_VOICE,
            "stop_key": "q",
        }
    )


def test_invoke_workflow_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="Input cannot be empty"):
        invoke_workflow("   \n")
