from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voice_agent.schemas import StructuredSummary, WorkflowSource
from voice_agent.workflow import invoke_workflow

DEFAULT_YOUTUBE_LINK = "https://www.youtube.com/watch?v=xzcaW7c98_s&list=PLvIrGFTu4-9SIwV0Y2JxyD_uMIwNqjD-I"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run voice agent transcription and summarization workflow."
    )
    parser.add_argument(
        "--source",
        choices=[mode.value for mode in WorkflowSource],
        default=os.getenv("WHISPER_SOURCE_MODE", WorkflowSource.LOCAL_FILE.value),
        help="Input source mode: live_voice or local_file.",
    )
    parser.add_argument(
        "--input",
        dest="workflow_input",
        default=None,
        help="Input source, either a YouTube URL or local file path.",
    )
    parser.add_argument(
        "--stop-key",
        default=os.getenv("LIVE_WHISPER_STOP_KEY", "q"),
        help="Stop key token for live_voice mode (press then Enter).",
    )
    parser.add_argument(
        "--youtube-link",
        dest="workflow_input",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    source = WorkflowSource(args.source)
    workflow_input = _resolve_workflow_input(
        source=source,
        workflow_input=args.workflow_input,
    )

    result_state = invoke_workflow(
        workflow_input,
        source=source,
        stop_key=args.stop_key,
    )

    if source == WorkflowSource.LIVE_VOICE:
        print("Workflow completed")
        print("Source: live_voice")
        print("\nTranscript:")
        print(result_state.get("live_transcript") or "(empty)")
        return

    summary = _coerce_summary(result_state.get("summary"))
    print("Workflow completed")
    print(f"Input: {workflow_input}")
    print(f"Transcript path: {result_state.get('transcript_path')}")
    print("\nSummary:")
    print(summary.summary)
    print("\nKey points:")
    for index, key_point in enumerate(summary.key_points, start=1):
        print(f"{index}. {key_point}")
    print("\nExtra information:")
    print(summary.extra_information or "None")


def _coerce_summary(summary_payload: object) -> StructuredSummary:
    if isinstance(summary_payload, StructuredSummary):
        return summary_payload
    if isinstance(summary_payload, dict):
        return StructuredSummary.model_validate(summary_payload)
    raise RuntimeError("Workflow did not return a structured summary.")


def _resolve_workflow_input(*, source: WorkflowSource, workflow_input: str | None) -> str:
    """Normalize CLI input by source mode."""
    if source == WorkflowSource.LIVE_VOICE:
        return ""
    if workflow_input is None:
        return DEFAULT_YOUTUBE_LINK
    return workflow_input


if __name__ == "__main__":
    main()
