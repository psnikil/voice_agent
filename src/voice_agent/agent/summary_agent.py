"""Summary agent implementation for transcript files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_community.tools.file_management.read import ReadFileTool
from langchain_ollama import ChatOllama

from voice_agent.agent.config import AgentSettings
from voice_agent.agent.prompts import build_summary_system_prompt
from voice_agent.schemas import READ_FILE_TOOL_SPEC, StructuredSummary

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRANSCRIPT_ROOT = PROJECT_ROOT / "data" / "temp"


def build_summary_agent(settings: AgentSettings | None = None):
    """Build a configured summary agent with file-read access."""

    configured_settings = settings or AgentSettings()
    read_file_tool = ReadFileTool(root_dir=str(TRANSCRIPT_ROOT))
    system_prompt = build_summary_system_prompt(
        tool_name=READ_FILE_TOOL_SPEC.name,
        tool_description=READ_FILE_TOOL_SPEC.description,
    )
    model = ChatOllama(
        model=configured_settings.ollama_model,
        base_url=configured_settings.ollama_base_url,
        temperature=configured_settings.ollama_temperature,
        num_ctx=50000,
    )
    return create_agent(
        model=model,
        tools=[read_file_tool],
        system_prompt=system_prompt,
        response_format=StructuredSummary,
        name="summary_agent",
    )


def run_summary_agent(
    *,
    transcript_path: str,
    settings: AgentSettings | None = None,
) -> StructuredSummary:
    """Run the summary agent against a transcript file path."""

    transcript = Path(transcript_path).expanduser().resolve()
    tool_path = _path_for_tool(transcript)
    user_prompt = (
        "Read the transcript file using the read_file tool and return a structured summary.\n"
        f"Transcript file path: {tool_path}"
    )
    agent = build_summary_agent(settings=settings)
    result = agent.invoke({"messages": [{"role": "user", "content": user_prompt}]})
    return _coerce_structured_summary(result)


def _coerce_structured_summary(payload: Any) -> StructuredSummary:
    if isinstance(payload, StructuredSummary):
        return payload

    if isinstance(payload, dict):
        structured_response = payload.get("structured_response")
        if structured_response is not None:
            return _coerce_structured_summary(structured_response)

        messages = payload.get("messages")
        if messages:
            return _coerce_structured_summary(_message_content(messages[-1]))

        return StructuredSummary.model_validate(payload)

    if isinstance(payload, str):
        return StructuredSummary.model_validate(_parse_json_object(payload))

    raise RuntimeError("Agent did not return a structured summary payload.")


def _message_content(message: Any) -> Any:
    if isinstance(message, dict):
        return message.get("content", "")
    return getattr(message, "content", message)


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Agent returned invalid JSON for structured summary.") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("Agent JSON summary must be an object.")
    return parsed


def _path_for_tool(transcript_path: Path) -> str:
    resolved_root = TRANSCRIPT_ROOT.resolve()
    resolved_transcript = transcript_path.resolve()
    if not resolved_transcript.is_file():
        raise FileNotFoundError(f"Transcript file does not exist: {resolved_transcript}")
    try:
        relative_path = resolved_transcript.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"Transcript path must be under {resolved_root}, got {resolved_transcript}"
        ) from exc
    return str(relative_path)
