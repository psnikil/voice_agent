"""Summary subagent for transcribe-then-summarize tasks."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from deepagents import CompiledSubAgent

from voice_agent.agent.config import AgentSettings
from voice_agent.agent.middleware import build_retry_middleware
from voice_agent.agent.summary_agent import run_summary_agent
from voice_agent.schemas import StructuredSummary
from voice_agent.utils.transcription import transcribe_source_input


def build_summary_subagent(settings: AgentSettings | None = None) -> CompiledSubAgent:
    """Build a compiled subagent that transcribes media then summarizes."""

    configured_settings = settings or AgentSettings()
    model = ChatOllama(
        model=configured_settings.ollama_model,
        base_url=configured_settings.ollama_base_url,
        temperature=configured_settings.ollama_temperature,
    )

    @tool
    def summarize_media(source_input: str) -> StructuredSummary:
        """Transcribe then summarize a local file or YouTube URL."""

        return run_summary_subagent_task(source_input=source_input, settings=configured_settings)

    summary_runnable = create_agent(
        model=model,
        tools=[summarize_media],
        system_prompt=(
            "You summarize audio or video sources. "
            "Call summarize_media once with the exact file path or YouTube URL from the task. "
            "Return the structured summary from the tool result."
        ),
        middleware=build_retry_middleware(),
        response_format=StructuredSummary,
        name="summary-agent",
    )

    return CompiledSubAgent(
        name="summary-agent",
        description=(
            "Transcribes and summarizes audio or video from a local file path or YouTube URL."
        ),
        runnable=summary_runnable,
    )


def run_summary_subagent_task(
    *,
    source_input: str,
    settings: AgentSettings | None = None,
) -> StructuredSummary:
    """Run transcribe + summary without delegating through the parent deep agent."""

    _transcription, transcript_path, _source_type = transcribe_source_input(source_input)
    return run_summary_agent(transcript_path=transcript_path, settings=settings)
