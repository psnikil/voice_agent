from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from voice_agent.agent import summary_agent
from voice_agent.agent.prompts import build_summary_system_prompt
from voice_agent.schemas import READ_FILE_TOOL_SPEC, StructuredSummary


def test_build_summary_system_prompt_formats_json_example_without_key_error() -> None:
    prompt = build_summary_system_prompt(
        tool_name=READ_FILE_TOOL_SPEC.name,
        tool_description=READ_FILE_TOOL_SPEC.description,
    )
    assert READ_FILE_TOOL_SPEC.name in prompt
    assert '"summary":' in prompt
    assert "{tool_name}" not in prompt


def test_path_for_tool_returns_relative_and_rejects_outside(tmp_path: Path) -> None:
    transcript_root = tmp_path / "data" / "temp"
    transcript_root.mkdir(parents=True)
    nested_file = transcript_root / "session" / "transcript.txt"
    nested_file.parent.mkdir(parents=True, exist_ok=True)
    nested_file.write_text("hello", encoding="utf-8")

    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("outside", encoding="utf-8")

    with patch.object(summary_agent, "TRANSCRIPT_ROOT", transcript_root):
        assert summary_agent._path_for_tool(nested_file) == "session/transcript.txt"
        with pytest.raises(ValueError, match="must be under"):
            summary_agent._path_for_tool(outside_file)


def test_run_summary_agent_builds_agent_and_invokes_with_transcript_path() -> None:
    structured = StructuredSummary(summary="summary", key_points=["point"])
    agent = Mock()
    agent.invoke.return_value = {"structured_response": structured}

    with (
        patch("voice_agent.agent.summary_agent.build_summary_agent", return_value=agent) as build_agent,
        patch("voice_agent.agent.summary_agent._path_for_tool", return_value="session/transcript.txt") as path_for_tool,
    ):
        result = summary_agent.run_summary_agent(transcript_path="/tmp/transcript.txt")

    assert result == structured
    build_agent.assert_called_once_with(settings=None)
    path_for_tool.assert_called_once()
    payload = agent.invoke.call_args.args[0]
    message = payload["messages"][0]["content"]
    assert "read_file tool" in message
    assert "Transcript file path: session/transcript.txt" in message


def test_coerce_structured_summary_handles_model_dict_and_invalid() -> None:
    structured = StructuredSummary(summary="brief", key_points=["a"])

    same_object = summary_agent._coerce_structured_summary({"structured_response": structured})
    assert same_object is structured

    coerced = summary_agent._coerce_structured_summary(
        {"structured_response": {"summary": "from dict", "key_points": ["k"]}}
    )
    assert isinstance(coerced, StructuredSummary)
    assert coerced.summary == "from dict"
    assert coerced.key_points == ["k"]

    with pytest.raises(RuntimeError, match="structured summary"):
        summary_agent._coerce_structured_summary({"structured_response": "invalid"})


def test_coerce_structured_summary_parses_json_string_from_message_content() -> None:
    json_payload = """
    {
        "summary": "A concise paragraph with the central narrative.",
        "key_points": ["point one", "point two"],
        "extra_information": "extra context"
    }
    """
    coerced = summary_agent._coerce_structured_summary(json_payload)
    assert coerced.summary.startswith("A concise paragraph")
    assert coerced.key_points == ["point one", "point two"]
    assert coerced.extra_information == "extra context"


def test_coerce_structured_summary_parses_agent_invoke_messages_payload() -> None:
    invoke_result = {
        "messages": [
            {"role": "user", "content": "summarize"},
            {
                "role": "assistant",
                "content": (
                    '{"summary": "done", "key_points": ["k"], "extra_information": null}'
                ),
            },
        ]
    }
    coerced = summary_agent._coerce_structured_summary(invoke_result)
    assert coerced.summary == "done"
    assert coerced.key_points == ["k"]
    assert coerced.extra_information is None
