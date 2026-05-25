from __future__ import annotations

from unittest.mock import patch

from voice_agent.utils.hitl import collect_hitl_decisions


def test_collect_hitl_decisions_returns_approve_decision_from_stdin() -> None:
    interrupt_value = {
        "action_requests": [
            {"name": "execute", "args": {"command": "echo hello"}},
        ],
        "review_configs": [
            {
                "action_name": "execute",
                "allowed_decisions": ["approve", "reject"],
            },
        ],
    }

    with patch("builtins.input", return_value="approve"):
        decisions = collect_hitl_decisions(interrupt_value)

    assert len(decisions) == 1
    assert decisions[0]["type"] == "approve"


def test_collect_hitl_decisions_returns_reject_decision_with_reason_from_stdin() -> None:
    interrupt_value = {
        "action_requests": [
            {"name": "transcribe_audio", "args": {"source_input": "sample.wav"}},
        ],
        "review_configs": [
            {
                "action_name": "transcribe_audio",
                "allowed_decisions": ["approve", "reject"],
            },
        ],
    }

    with patch("builtins.input", side_effect=["reject", "wrong file path"]):
        decisions = collect_hitl_decisions(interrupt_value)

    assert len(decisions) == 1
    assert decisions[0]["type"] == "reject"
    assert decisions[0]["message"] == "wrong file path"


def test_collect_hitl_decisions_collects_one_decision_per_action_request() -> None:
    interrupt_value = {
        "action_requests": [
            {"name": "execute", "args": {"command": "ls"}},
            {"name": "ask_user", "args": {"question": "Which file?"}},
        ],
        "review_configs": [
            {
                "action_name": "execute",
                "allowed_decisions": ["approve", "reject"],
            },
            {
                "action_name": "ask_user",
                "allowed_decisions": ["approve", "reject"],
            },
        ],
    }

    with patch("builtins.input", side_effect=["approve", "reject", ""]):
        decisions = collect_hitl_decisions(interrupt_value)

    assert len(decisions) == 2
    assert decisions[0]["type"] == "approve"
    assert decisions[1]["type"] == "reject"
    assert "type" in decisions[0]
    assert "type" in decisions[1]
