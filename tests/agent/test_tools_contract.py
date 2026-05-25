from __future__ import annotations

import pytest
from langgraph.graph import END
from pydantic import ValidationError

from voice_agent.agent.tools import ask_user, transcribe_audio
from voice_agent.schemas import DeepAgentTurnSummary
from voice_agent.workflow.graph import _route_after_voice


def test_transcribe_audio_tool_name_and_source_input_schema() -> None:
    assert transcribe_audio.name == "transcribe_audio"

    schema = transcribe_audio.args_schema.model_json_schema()
    properties = schema["properties"]
    assert "source_input" in properties
    assert properties["source_input"]["type"] == "string"
    assert schema["required"] == ["source_input"]


def test_ask_user_tool_name_and_question_schema() -> None:
    assert ask_user.name == "ask_user"

    schema = ask_user.args_schema.model_json_schema()
    properties = schema["properties"]
    assert "question" in properties
    assert properties["question"]["type"] == "string"
    assert schema["required"] == ["question"]


def test_deep_agent_turn_summary_requires_summary_key_outcomes_and_artifacts() -> None:
    summary = DeepAgentTurnSummary(
        summary="Session completed.",
        key_outcomes=["Transcribed audio", "Saved report"],
        artifacts=["data/temp/transcript.txt"],
    )

    payload = summary.model_dump()
    assert payload["summary"] == "Session completed."
    assert payload["key_outcomes"] == ["Transcribed audio", "Saved report"]
    assert payload["artifacts"] == ["data/temp/transcript.txt"]


def test_deep_agent_turn_summary_defaults_key_outcomes_and_artifacts() -> None:
    summary = DeepAgentTurnSummary.model_validate({"summary": "only summary"})

    payload = summary.model_dump()
    assert payload["summary"] == "only summary"
    assert payload["key_outcomes"] == []
    assert payload["artifacts"] == []


def test_deep_agent_turn_summary_requires_summary_field() -> None:
    with pytest.raises(ValidationError):
        DeepAgentTurnSummary.model_validate({"key_outcomes": [], "artifacts": []})


def test_route_after_voice_routes_to_end_or_deep_agent() -> None:
    assert _route_after_voice({"should_exit": True}) == END
    assert _route_after_voice({"should_exit": False}) == "deep_agent"
