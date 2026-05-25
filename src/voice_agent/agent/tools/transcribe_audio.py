"""Whisper transcription tool for the deep agent."""

from __future__ import annotations

from langchain.tools import tool

from voice_agent.schemas import TranscribeToolResult
from voice_agent.utils.transcription import transcribe_source_input


@tool
def transcribe_audio(source_input: str) -> TranscribeToolResult:
    """Transcribe a local media file path or YouTube URL and save the transcript."""

    transcription, transcript_path, source_type = transcribe_source_input(source_input)
    return TranscribeToolResult(
        transcript_path=transcript_path,
        full_text=transcription.full_text,
        source_type=source_type,
    )
