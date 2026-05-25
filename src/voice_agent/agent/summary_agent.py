"""Summary agent implementation for transcript files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_community.tools.file_management.read import ReadFileTool
from langchain_ollama import ChatOllama

from voice_agent.agent.config import AgentSettings
from voice_agent.agent.middleware import build_retry_middleware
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
    )
    return create_agent(
        model=model,
        tools=[read_file_tool],
        system_prompt=system_prompt,
        middleware=build_retry_middleware(),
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


def _coerce_structured_summary(result: dict[str, Any] | str) -> StructuredSummary:
    if isinstance(result, str):
        return StructuredSummary.model_validate_json(result)

    structured_response = result.get("structured_response")
    if isinstance(structured_response, StructuredSummary):
        return structured_response
    if isinstance(structured_response, dict):
        return StructuredSummary.model_validate(structured_response)

    messages = result.get("messages")
    if messages:
        last_message = messages[-1]
        content = (
            last_message.get("content")
            if isinstance(last_message, dict)
            else getattr(last_message, "content", None)
        )
        if isinstance(content, StructuredSummary):
            return content
        if isinstance(content, dict):
            return StructuredSummary.model_validate(content)
        if isinstance(content, str) and content.strip():
            return StructuredSummary.model_validate_json(content)

    raise RuntimeError("Agent did not return a structured summary payload.")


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
