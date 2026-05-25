"""Workflow node implementations."""

from __future__ import annotations

import asyncio
import threading

from voice_agent.agent.deep_agent import run_deep_agent_turn
from voice_agent.schemas import DeepAgentTurnSummary, WorkflowState

QUIT_TOKENS = {"q", "quit"}


def live_voice_node(state: WorkflowState) -> WorkflowState:
    """Capture a voice task or quit command; any Enter press stops recording."""

    from voice_agent.models.live_whisper import LiveWhisperConfig, LiveWhisperSession

    stop_requested = threading.Event()
    listener = threading.Thread(
        target=_wait_for_enter_stop,
        args=(stop_requested,),
        daemon=True,
    )
    listener.start()

    live_config = LiveWhisperConfig.from_env()
    session = LiveWhisperSession(config=live_config, stop_signal=stop_requested.is_set)
    print("Speak your task. Press Enter to finish. Say 'quit' to exit.")
    final_transcript = asyncio.run(session.run())
    listener.join(timeout=0.1)

    normalized = (final_transcript or "").strip()
    print("Voice transcript:")
    print(normalized or "(empty)")

    if _is_quit_transcript(normalized):
        return {
            "live_transcript": normalized,
            "should_exit": True,
        }

    if not normalized:
        print("No task detected. Speak again or say 'quit' to exit.")
        return {
            "live_transcript": normalized,
            "should_exit": False,
        }

    return {
        "live_transcript": normalized,
        "task": normalized,
        "should_exit": False,
    }


def deep_agent_node(state: WorkflowState) -> WorkflowState:
    """Run the deep agent for the current voice task and print the turn summary."""

    if state.get("should_exit"):
        return {}

    task = (state.get("task") or "").strip()
    if not task:
        return {}

    thread_id = state.get("deep_agent_thread_id")
    turn_summary, conversation_thread = run_deep_agent_turn(
        task=task,
        thread_id=thread_id,
    )
    _print_turn_summary(turn_summary)
    return {
        "turn_summary": turn_summary,
        "deep_agent_thread_id": conversation_thread,
    }


def transcribe_file_node(state: WorkflowState) -> WorkflowState:
    """Backward-compatible helper: transcribe from user_input in legacy callers."""

    from voice_agent.utils.transcription import transcribe_source_input

    user_input = state.get("task") or state.get("live_transcript") or ""
    if not user_input.strip():
        raise ValueError("A task or transcript is required for transcription.")
    transcription, transcript_path, source_type = transcribe_source_input(user_input)
    return {
        "task": user_input,
        "live_transcript": user_input,
        "turn_summary": DeepAgentTurnSummary(
            summary=transcription.full_text[:500],
            key_outcomes=[f"Transcribed via {source_type.value}"],
            artifacts=[transcript_path],
        ),
    }


def summarize_node(state: WorkflowState) -> WorkflowState:
    """Backward-compatible helper for summary-only runs."""

    from voice_agent.agent.summary_agent import run_summary_agent

    transcript_path = _transcript_path_from_state(state)
    summary = run_summary_agent(transcript_path=transcript_path)
    return {
        "turn_summary": DeepAgentTurnSummary(
            summary=summary.summary,
            key_outcomes=summary.key_points,
            artifacts=[transcript_path],
        ),
    }


def router_node(state: WorkflowState) -> WorkflowState:
    """Deprecated router kept for tests importing the symbol."""

    return {}


def transcribe_node(state: WorkflowState) -> WorkflowState:
    """Backward-compatible alias."""

    return transcribe_file_node(state)


def _wait_for_enter_stop(stop_requested: threading.Event) -> None:
    while not stop_requested.is_set():
        try:
            input()
        except EOFError:
            stop_requested.set()
            return
        stop_requested.set()
        return


def _is_quit_transcript(transcript: str) -> bool:
    return (transcript.strip().lower()).strip(".") in QUIT_TOKENS


def _print_turn_summary(turn_summary: DeepAgentTurnSummary) -> None:
    print("\nTurn summary:")
    print(turn_summary.summary)
    if turn_summary.key_outcomes:
        print("\nKey outcomes:")
        for index, outcome in enumerate(turn_summary.key_outcomes, start=1):
            print(f"{index}. {outcome}")
    if turn_summary.artifacts:
        print("\nArtifacts:")
        for index, artifact in enumerate(turn_summary.artifacts, start=1):
            print(f"{index}. {artifact}")


def _transcript_path_from_state(state: WorkflowState) -> str:
    artifacts = []
    turn_summary = state.get("turn_summary")
    if isinstance(turn_summary, DeepAgentTurnSummary):
        artifacts = turn_summary.artifacts
    elif isinstance(turn_summary, dict):
        artifacts = turn_summary.get("artifacts", [])
    if artifacts:
        return str(artifacts[0])
    raise ValueError("transcript_path is required before summarize_node executes.")
