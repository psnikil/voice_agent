"""CLI handlers for deep-agent human-in-the-loop interrupts."""

from __future__ import annotations

from typing import Any


def collect_hitl_decisions(interrupt_value: dict[str, Any]) -> list[dict[str, Any]]:
    """Prompt the user for each pending HITL action and return resume decisions."""

    action_requests = interrupt_value["action_requests"]
    review_configs = interrupt_value["review_configs"]
    config_map = {cfg["action_name"]: cfg for cfg in review_configs}
    decisions: list[dict[str, Any]] = []

    for action in action_requests:
        tool_name = action["name"]
        tool_args = action.get("args", {})
        review_config = config_map[tool_name]
        allowed = review_config["allowed_decisions"]
        print(f"\nPending action: {tool_name}")
        print(f"Arguments: {tool_args}")
        print(f"Allowed decisions: {', '.join(allowed)}")

        if "respond" in allowed and len(allowed) == 1:
            response = input("Your response: ").strip()
            decisions.append({"type": "respond", "message": response})
            continue

        if tool_name == "ask_user" and "respond" in allowed:
            response = input("Your response: ").strip()
            decisions.append({"type": "respond", "message": response})
            continue

        if tool_name == "transcribe_audio" and "respond" in allowed:
            choice = _prompt_choice(allowed, default="approve")
            if choice == "respond":
                source_input = input("Source path or YouTube URL: ").strip()
                decisions.append({"type": "respond", "message": source_input})
                continue
            if choice == "approve":
                decisions.append({"type": "approve"})
                continue
            if choice == "reject":
                reason = input("Rejection reason (optional): ").strip()
                decisions.append({"type": "reject", "message": reason or "Rejected by user."})
                continue

        choice = _prompt_choice(allowed, default="approve")
        if choice == "approve":
            decisions.append({"type": "approve"})
        elif choice == "reject":
            reason = input("Rejection reason (optional): ").strip()
            decisions.append({"type": "reject", "message": reason or "Rejected by user."})
        elif choice == "edit":
            decisions.append(_collect_edit_decision(action))
        elif choice == "respond":
            response = input("Your response: ").strip()
            decisions.append({"type": "respond", "message": response})

    return decisions


def _prompt_choice(allowed: list[str], *, default: str) -> str:
    prompt = f"Decision [{', '.join(allowed)}] (default {default}): "
    while True:
        value = input(prompt).strip().lower() or default
        if value in allowed:
            return value
        print(f"Choose one of: {', '.join(allowed)}")


def _collect_edit_decision(action: dict[str, Any]) -> dict[str, Any]:
    tool_name = action["name"]
    original_args = dict(action.get("args", {}))
    print(f"Editing arguments for {tool_name}. Press Enter to keep each value.")
    edited_args: dict[str, Any] = {}
    for key, value in original_args.items():
        raw = input(f"  {key} [{value}]: ").strip()
        edited_args[key] = raw if raw else value
    return {
        "type": "edit",
        "edited_action": {
            "name": tool_name,
            "args": edited_args,
        },
    }
