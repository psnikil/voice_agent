"""Tool metadata schema for agent-facing tool descriptions."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class AgentToolSpec(BaseModel):
    """Serializable metadata for tools exposed to an agent."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str


READ_FILE_TOOL_SPEC = AgentToolSpec(
    name="read_file",
    description="Reads a transcript text file from disk and returns its contents.",
)
