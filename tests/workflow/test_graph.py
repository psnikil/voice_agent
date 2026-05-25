from __future__ import annotations

from unittest.mock import Mock, patch

import pytest

from voice_agent.workflow.graph import build_graph, invoke_workflow


def test_build_graph_compiles_and_invokes_both_nodes() -> None:
    calls: list[str] = []

    def fake_transcribe(state: dict[str, str]) -> dict[str, str]:
        calls.append("transcribe")
        assert state["user_input"] == "meeting notes"
        return {"transcript_path": "data/temp/meeting.txt"}

    def fake_summarize(state: dict[str, str]) -> dict[str, dict[str, str]]:
        calls.append("summarize")
        assert state["transcript_path"] == "data/temp/meeting.txt"
        return {"summary": {"summary": "done"}}

    with (
        patch("voice_agent.workflow.graph.transcribe_node", side_effect=fake_transcribe) as transcribe,
        patch("voice_agent.workflow.graph.summarize_node", side_effect=fake_summarize) as summarize,
    ):
        graph = build_graph()
        result = graph.invoke({"user_input": "meeting notes"})

    assert calls == ["transcribe", "summarize"]
    assert result["transcript_path"] == "data/temp/meeting.txt"
    assert result["summary"] == {"summary": "done"}
    transcribe.assert_called_once()
    summarize.assert_called_once()


def test_invoke_workflow_trims_input_and_calls_graph() -> None:
    graph = Mock()
    graph.invoke.return_value = {"summary": {"summary": "ok"}}

    with patch("voice_agent.workflow.graph.build_graph", return_value=graph) as build:
        result = invoke_workflow("  hello world  \n")

    assert result == {"summary": {"summary": "ok"}}
    build.assert_called_once_with()
    graph.invoke.assert_called_once_with({"user_input": "hello world"})


def test_invoke_workflow_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="Input cannot be empty"):
        invoke_workflow("   \n")
