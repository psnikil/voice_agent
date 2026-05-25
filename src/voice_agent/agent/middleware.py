"""Shared LangChain agent middleware for deep and summary agents."""

from __future__ import annotations

from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelRetryMiddleware,
    ToolRetryMiddleware,
)

HITL_POLICY: dict[str, bool | dict[str, list[str]]] = {
    "execute": True,
    "write_file": {"allowed_decisions": ["approve", "reject"]},
    "edit_file": {"allowed_decisions": ["approve", "reject"]},
    "transcribe_audio": {"allowed_decisions": ["approve", "respond"]},
    "ask_user": {"allowed_decisions": ["respond"]},
}


def build_retry_middleware() -> list[ModelRetryMiddleware | ToolRetryMiddleware]:
    """Return model and tool retry middleware for transient failures."""

    return [
        ModelRetryMiddleware(max_retries=2, on_failure="continue"),
        ToolRetryMiddleware(max_retries=2, on_failure="continue"),
    ]


def build_hitl_middleware(
    interrupt_on: dict[str, bool | dict[str, list[str]]] | None = None,
) -> HumanInTheLoopMiddleware:
    """Return human-in-the-loop middleware for sensitive tool calls."""

    return HumanInTheLoopMiddleware(
        interrupt_on=interrupt_on or HITL_POLICY,
        description_prefix="Action requires approval",
    )
