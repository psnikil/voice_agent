from __future__ import annotations

from langchain.agents.middleware import ModelRetryMiddleware, ToolRetryMiddleware
from langchain.agents.middleware.human_in_the_loop import HumanInTheLoopMiddleware

from voice_agent.agent.middleware import HITL_POLICY, build_hitl_middleware, build_retry_middleware


def test_build_retry_middleware_returns_model_and_tool_retry_instances() -> None:
    middleware = build_retry_middleware()

    assert isinstance(middleware, list)
    assert len(middleware) == 2
    assert isinstance(middleware[0], ModelRetryMiddleware)
    assert isinstance(middleware[1], ToolRetryMiddleware)


def test_build_hitl_middleware_returns_human_in_the_loop_instance() -> None:
    middleware = build_hitl_middleware()

    assert isinstance(middleware, HumanInTheLoopMiddleware)


def test_hitl_policy_includes_required_tool_keys() -> None:
    for tool_name in ("execute", "transcribe_audio", "ask_user"):
        assert tool_name in HITL_POLICY
