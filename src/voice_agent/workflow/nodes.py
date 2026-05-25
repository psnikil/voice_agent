"""Workflow node implementations."""

from __future__ import annotations

import asyncio
import os
import threading

from voice_agent.agent.summary_agent import run_summary_agent
from voice_agent.models.whisper import WhisperTranscriptionService
from voice_agent.schemas import WorkflowSource, WorkflowState
from voice_agent.utils.source_routing import (
    classify_user_input,
    preprocess_source,
    resolve_workflow_source,
)
from voice_agent.utils.transcript_io import save_transcript_text


def router_node(state: WorkflowState) -> WorkflowState:
    """Resolve routing source mode for graph branching."""

    source = resolve_workflow_source(state.get("source"))
    return {"source": source}


def live_voice_node(state: WorkflowState) -> WorkflowState:
    from voice_agent.models.live_whisper import LiveWhisperConfig, LiveWhisperSession

    """Run live whisper session and print final transcript."""

    stop_key = _resolve_stop_key(state.get("stop_key"))
    stop_requested = threading.Event()
    listener = threading.Thread(
        target=_wait_for_stop_key,
        args=(stop_key, stop_requested),
        daemon=True,
    )
    listener.start()

    live_config = LiveWhisperConfig.from_env()
    session = LiveWhisperSession(config=live_config, stop_signal=stop_requested.is_set)
    print(f"Live voice mode started. Type '{stop_key}' then Enter to stop.")
    final_transcript = asyncio.run(session.run())
    listener.join(timeout=0.1)
    print("Final transcript:")
    print(final_transcript or "(empty)")
    return {
        "source": WorkflowSource.LIVE_VOICE,
        "live_transcript": final_transcript,
    }


def transcribe_file_node(state: WorkflowState) -> WorkflowState:
    """Transcribe local/youtube input and persist transcript to data/temp."""

    user_input = state["user_input"]
    source_type = classify_user_input(user_input)
    source_audio = preprocess_source(user_input, source_type)
    transcription = WhisperTranscriptionService().transcribe(source_audio)
    transcript_path = save_transcript_text(
        text=transcription.full_text,
        source_type=source_type,
        source_input=user_input,
        metadata=source_audio.metadata,
    )
    return {
        "source": WorkflowSource.LOCAL_FILE,
        "source_type": source_type,
        "transcription": transcription,
        "transcript_path": str(transcript_path),
    }


def transcribe_node(state: WorkflowState) -> WorkflowState:
    """Backward-compatible alias for file transcription node."""

    return transcribe_file_node(state)


def summarize_node(state: WorkflowState) -> WorkflowState:
    """Create structured summary from persisted transcript file."""

    transcript_path = state.get("transcript_path")
    if not transcript_path:
        raise ValueError("transcript_path is required before summarize_node executes.")
    summary = run_summary_agent(transcript_path=transcript_path)
    return {"summary": summary}


def _resolve_stop_key(stop_key: str | None) -> str:
    if stop_key:
        return stop_key.strip()
    default_key = os.getenv("LIVE_WHISPER_STOP_KEY", "q").strip()
    return default_key or "q"


def _wait_for_stop_key(stop_key: str, stop_requested: threading.Event) -> None:
    while not stop_requested.is_set():
        try:
            user_value = input()
        except EOFError:
            stop_requested.set()
            return
        if user_value.strip() == stop_key:
            stop_requested.set()
            return
