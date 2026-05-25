"""State schema used by the LangGraph workflow."""

from __future__ import annotations

from typing import TypedDict

from voice_agent.schemas.source_audio import SourceType, TranscriptionResult, WorkflowSource
from voice_agent.schemas.summary import StructuredSummary


class WorkflowState(TypedDict, total=False):
    """Graph state shared between workflow nodes."""

    user_input: str
    source: WorkflowSource
    stop_key: str
    live_transcript: str
    source_type: SourceType
    transcript_path: str
    transcription: TranscriptionResult
    summary: StructuredSummary
    error: str
