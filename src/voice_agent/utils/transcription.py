"""Shared batch transcription helpers for workflow nodes and agent tools."""

from __future__ import annotations

from voice_agent.models.whisper import WhisperTranscriptionService
from voice_agent.schemas import SourceType, TranscriptionResult
from voice_agent.utils.source_routing import classify_user_input, preprocess_source
from voice_agent.utils.transcript_io import save_transcript_text


def transcribe_source_input(source_input: str) -> tuple[TranscriptionResult, str, SourceType]:
    """Transcribe a YouTube URL or local file and persist the transcript."""

    source_type = classify_user_input(source_input)
    source_audio = preprocess_source(source_input, source_type)
    transcription = WhisperTranscriptionService().transcribe(source_audio)
    transcript_path = save_transcript_text(
        text=transcription.full_text,
        source_type=source_type,
        source_input=source_input,
        metadata=source_audio.metadata,
    )
    return transcription, str(transcript_path), source_type
