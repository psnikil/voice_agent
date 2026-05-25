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

TRANSCRIBE_AUDIO_TOOL_SPEC = AgentToolSpec(
    name="transcribe_audio",
    description=(
        "Transcribe a local audio/video file or YouTube URL with Whisper and save "
        "the transcript under data/temp."
    ),
)

ASK_USER_TOOL_SPEC = AgentToolSpec(
    name="ask_user",
    description=(
        "Ask the user a clarifying question (file path, YouTube link, or missing detail). "
        "Execution pauses for a human response."
    ),
)
