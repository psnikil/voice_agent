"""Structured summary schema returned by the summary agent."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class StructuredSummary(BaseModel):
    """Structured summary payload for transcript summarization output."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)
    key_points: list[str] = Field(default_factory=list)
    extra_information: str | None = None
