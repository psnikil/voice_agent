"""Workflow node implementations."""

from __future__ import annotations

from voice_agent.agent.summary_agent import run_summary_agent
from voice_agent.models.whisper import WhisperTranscriptionService
from voice_agent.schemas import WorkflowState
from voice_agent.utils.source_routing import classify_user_input, preprocess_source
from voice_agent.utils.transcript_io import save_transcript_text


def transcribe_node(state: WorkflowState) -> WorkflowState:
    """Transcribe user input and persist transcript to data/temp."""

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
        "source_type": source_type,
        "transcription": transcription,
        "transcript_path": str(transcript_path),
    }


def summarize_node(state: WorkflowState) -> WorkflowState:
    """Create structured summary from persisted transcript file."""

    transcript_path = state.get("transcript_path")
    if not transcript_path:
        raise ValueError("transcript_path is required before summarize_node executes.")
    summary = run_summary_agent(transcript_path=transcript_path)
    return {"summary": summary}
