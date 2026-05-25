"""Normalize backend-specific responses into unified transcription schema."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from langchain_core.documents import Document

from voice_agent.schemas import (
    SourceAudio,
    TranscriptSegment,
    TranscriptionResult,
    WhisperBackend,
)

_TIMESTAMP_PATTERN = re.compile(r"\[(?P<start>\d+(?:\.\d+)?)s\s*->\s*(?P<end>\d+(?:\.\d+)?)s\]")


def from_python_whisper(
    source_audio: SourceAudio,
    *,
    backend: WhisperBackend,
    model_name: str,
    payload: dict[str, Any],
) -> TranscriptionResult:
    """Build a unified result from python whisper dictionary payload."""
    segments: list[TranscriptSegment] = []
    raw_segments = payload.get("segments") or []
    for segment in raw_segments:
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", start))
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                start=start,
                end=end,
                text=text,
                confidence=_coerce_confidence(segment.get("avg_logprob")),
            )
        )

    return TranscriptionResult(
        source=source_audio,
        backend=backend,
        model_name=model_name,
        language=_safe_text(payload.get("language")),
        full_text=_safe_text(payload.get("text")) or " ".join(segment.text for segment in segments).strip(),
        segments=segments,
        metadata={"task": payload.get("task"), "raw_segment_count": len(raw_segments)},
    )


def from_openai_whisper_local(
    source_audio: SourceAudio,
    *,
    model_name: str,
    docs: Iterable[Document],
) -> TranscriptionResult:
    """Build unified result from OpenAIWhisperParserLocal docs output."""
    doc_list = list(docs)
    joined_text = " ".join(doc.page_content.strip() for doc in doc_list if doc.page_content).strip()
    segments: list[TranscriptSegment] = []
    if joined_text:
        segments.append(TranscriptSegment(start=0, end=0, text=joined_text))

    return TranscriptionResult(
        source=source_audio,
        backend=WhisperBackend.OPENAI_WHISPER_LOCAL,
        model_name=model_name,
        language=None,
        full_text=joined_text,
        segments=segments,
        metadata={"documents": len(doc_list)},
    )


def from_faster_whisper_docs(
    source_audio: SourceAudio,
    *,
    model_name: str,
    docs: Iterable[Document],
) -> TranscriptionResult:
    """Build unified result from FasterWhisperParser docs output."""
    parsed_segments: list[TranscriptSegment] = []
    language: str | None = None
    all_docs = list(docs)

    for index, doc in enumerate(all_docs):
        text = doc.page_content.strip()
        if not text:
            continue
        metadata = doc.metadata or {}
        start, end = _parse_timestamps(metadata.get("timestamps"), fallback_index=index)
        if language is None:
            language = _safe_text(metadata.get("language"))
        parsed_segments.append(TranscriptSegment(start=start, end=end, text=text))

    full_text = " ".join(segment.text for segment in parsed_segments).strip()
    return TranscriptionResult(
        source=source_audio,
        backend=WhisperBackend.FASTER_WHISPER,
        model_name=model_name,
        language=language,
        full_text=full_text,
        segments=parsed_segments,
        metadata={"documents": len(all_docs)},
    )


def _parse_timestamps(value: Any, *, fallback_index: int) -> tuple[float, float]:
    if isinstance(value, str):
        match = _TIMESTAMP_PATTERN.match(value.strip())
        if match:
            start = float(match.group("start"))
            end = float(match.group("end"))
            return start, end
    # deterministic fallback if parser metadata is missing
    start = float(fallback_index)
    end = start
    return start, end


def _safe_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _coerce_confidence(value: Any) -> float | None:
    if value is None:
        return None
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    if 0 <= confidence <= 1:
        return confidence
    return None
