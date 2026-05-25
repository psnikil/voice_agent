from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voice_agent.schemas import DeepAgentTurnSummary
from voice_agent.utils.langsmith_tracing import configure_langsmith_tracing
from voice_agent.workflow import invoke_workflow


def main() -> None:
    """Run the voice-only deep-agent session until the user says quit."""

    tracing_settings = configure_langsmith_tracing()
    if tracing_settings.langsmith_tracing:
        print(f"LangSmith tracing enabled (project={tracing_settings.langsmith_project}).")

    result_state = invoke_workflow()
    turn_summary = result_state.get("turn_summary")
    if turn_summary is not None:
        _print_final_summary(turn_summary)
    print("Session ended.")


def _print_final_summary(turn_summary: DeepAgentTurnSummary | dict[str, object]) -> None:
    if isinstance(turn_summary, dict):
        summary = DeepAgentTurnSummary.model_validate(turn_summary)
    else:
        summary = turn_summary
    print("\nLast turn summary:")
    print(summary.summary)


if __name__ == "__main__":
    main()
