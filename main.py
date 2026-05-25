from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voice_agent.schemas import StructuredSummary
from voice_agent.workflow import invoke_workflow

DEFAULT_YOUTUBE_LINK = "https://www.youtube.com/watch?v=xzcaW7c98_s&list=PLvIrGFTu4-9SIwV0Y2JxyD_uMIwNqjD-I"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run voice agent transcription and summarization workflow."
    )
    parser.add_argument(
        "--input",
        dest="workflow_input",
        default=DEFAULT_YOUTUBE_LINK,
        help="Input source, either a YouTube URL or local file path.",
    )
    parser.add_argument(
        "--youtube-link",
        dest="workflow_input",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    result_state = invoke_workflow(args.workflow_input)
    summary = _coerce_summary(result_state.get("summary"))
    print("Workflow completed")
    print(f"Input: {args.workflow_input}")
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


if __name__ == "__main__":
    main()
