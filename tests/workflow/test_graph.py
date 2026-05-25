from __future__ import annotations

from unittest.mock import Mock, patch

import pytest
from langgraph.graph import END

from voice_agent.schemas import DeepAgentTurnSummary
from voice_agent.workflow.graph import _route_after_voice, build_graph, invoke_workflow


def test_build_graph_loops_voice_and_deep_agent_until_quit() -> None:
    calls: list[str] = []

    def fake_live_voice(state: dict[str, object]) -> dict[str, object]:
        calls.append("live_voice")
        if len(calls) == 1:
            return {"task": "first task", "should_exit": False}
        return {"live_transcript": "quit", "should_exit": True}

    def fake_deep_agent(state: dict[str, object]) -> dict[str, object]:
        calls.append("deep_agent")
        return {
            "turn_summary": DeepAgentTurnSummary(
                summary="done",
                key_outcomes=["ok"],
                artifacts=["data/temp/a.txt"],
            ),
            "deep_agent_thread_id": "thread-1",
        }

    with (
        patch("voice_agent.workflow.graph.live_voice_node", side_effect=fake_live_voice),
        patch("voice_agent.workflow.graph.deep_agent_node", side_effect=fake_deep_agent),
    ):
        graph = build_graph()
        result = graph.invoke({})

    assert calls == ["live_voice", "deep_agent", "live_voice"]
    assert result["should_exit"] is True
    assert result["turn_summary"].summary == "done"


def test_route_after_voice_exits_on_should_exit() -> None:
    assert _route_after_voice({"should_exit": True}) == END
    assert _route_after_voice({"should_exit": False}) == "deep_agent"


def test_invoke_workflow_calls_compiled_graph() -> None:
    graph = Mock()
    graph.invoke.return_value = {
        "turn_summary": DeepAgentTurnSummary(summary="ok"),
        "should_exit": True,
    }

    with patch("voice_agent.workflow.graph.build_graph", return_value=graph) as build:
        result = invoke_workflow()

    assert result["turn_summary"].summary == "ok"
    build.assert_called_once_with()
    graph.invoke.assert_called_once_with({})


def test_build_graph_skips_deep_agent_when_quit_on_first_voice() -> None:
    calls: list[str] = []

    def fake_live_voice(_state: dict[str, object]) -> dict[str, object]:
        calls.append("live_voice")
        return {"live_transcript": "quit", "should_exit": True}

    with (
        patch("voice_agent.workflow.graph.live_voice_node", side_effect=fake_live_voice),
        patch("voice_agent.workflow.graph.deep_agent_node") as deep_agent,
    ):
        graph = build_graph()
        result = graph.invoke({})

    assert calls == ["live_voice"]
    deep_agent.assert_not_called()
    assert result["should_exit"] is True
