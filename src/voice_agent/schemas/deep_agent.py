"""Schemas for deep agent turn output and transcription tool results."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from voice_agent.schemas.source_audio import SourceType


class DeepAgentTurnSummary(BaseModel):
    """Structured summary of work completed in one deep-agent turn."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="Concise narrative of what was completed this turn.")
    key_outcomes: list[str] = Field(
        default_factory=list,
        description="Major outcomes, decisions, or deliverables from this turn.",
    )
    artifacts: list[str] = Field(
        default_factory=list,
        description="File paths, URLs, or artifact identifiers produced or used.",
    )


class TranscribeToolResult(BaseModel):
    """Result returned by the transcribe_audio agent tool."""

    model_config = ConfigDict(extra="forbid")

    transcript_path: str
    full_text: str
    source_type: SourceType
