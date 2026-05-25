"""Deep agent orchestration for voice-driven tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, LocalShellBackend, StateBackend
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from voice_agent.agent.config import AgentSettings
from voice_agent.agent.middleware import build_hitl_middleware, build_retry_middleware
from voice_agent.agent.prompts.deep_system import build_deep_system_prompt
from voice_agent.agent.subagents.summarize import build_summary_subagent
from voice_agent.agent.tools import ask_user, transcribe_audio
from voice_agent.schemas import DeepAgentTurnSummary
from voice_agent.utils.hitl import collect_hitl_decisions

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def build_deep_agent(settings: AgentSettings | None = None):
    """Build the configured deep agent with tools, subagents, and middleware."""

    configured_settings = settings or AgentSettings()
    model = ChatOllama(
        model=configured_settings.ollama_model,
        base_url=configured_settings.ollama_base_url,
        temperature=configured_settings.ollama_temperature,
    )
    backend = CompositeBackend(
        default=StateBackend(),
        routes={
            "/workspace/": LocalShellBackend(
                root_dir=str(PROJECT_ROOT),
                virtual_mode=True,
            ),
        },
    )
    return create_deep_agent(
        model=model,
        tools=[transcribe_audio, ask_user],
        system_prompt=build_deep_system_prompt(),
        subagents=[build_summary_subagent(settings=configured_settings)],
        middleware=[*build_retry_middleware(), build_hitl_middleware()],
        backend=backend,
        checkpointer=MemorySaver(),
        response_format=DeepAgentTurnSummary,
        name="voice-deep-agent",
    )


def run_deep_agent_turn(
    *,
    task: str,
    thread_id: str | None = None,
    settings: AgentSettings | None = None,
) -> tuple[DeepAgentTurnSummary, str]:
    """Run one deep-agent turn, handling HITL interrupts until completion."""

    agent = build_deep_agent(settings=settings)
    conversation_thread = thread_id or str(uuid4())
    config = {"configurable": {"thread_id": conversation_thread}}
    payload = {"messages": [{"role": "user", "content": task}]}

    result = agent.invoke(payload, config=config, version="v2")
    while getattr(result, "interrupts", None):
        interrupt_value = result.interrupts[0].value
        decisions = collect_hitl_decisions(interrupt_value)
        result = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config,
            version="v2",
        )

    turn_summary = _coerce_turn_summary(result)
    return turn_summary, conversation_thread


def _coerce_turn_summary(result: Any) -> DeepAgentTurnSummary:
    value = getattr(result, "value", result)
    if isinstance(value, dict):
        structured = value.get("structured_response")
        if isinstance(structured, DeepAgentTurnSummary):
            return structured
        if isinstance(structured, dict):
            return DeepAgentTurnSummary.model_validate(structured)

    messages = value.get("messages", []) if isinstance(value, dict) else []
    if messages:
        last_content = messages[-1].content
        if isinstance(last_content, str) and last_content.strip():
            return DeepAgentTurnSummary(
                summary=last_content.strip(),
                key_outcomes=[],
                artifacts=[],
            )

    raise RuntimeError("Deep agent did not return a turn summary.")
