"""State schema used by the voice-only LangGraph workflow."""

from __future__ import annotations

from typing import TypedDict

from voice_agent.schemas.deep_agent import DeepAgentTurnSummary


class WorkflowState(TypedDict, total=False):
    """Graph state shared between live voice and deep agent nodes."""

    live_transcript: str
    task: str
    turn_summary: DeepAgentTurnSummary
    deep_agent_thread_id: str
    should_exit: bool
    error: str
