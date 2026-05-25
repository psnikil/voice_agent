"""Typed payloads for live whisper queue messages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# TODO: should these be using pydantic and within the schema folder?
@dataclass(slots=True)
class AudioChunk:
    """A single microphone chunk captured by the producer."""

    chunk_id: int
    created_at: float
    sample_rate: int
    samples: np.ndarray


@dataclass(slots=True)
class TranscribedChunk:
    """Text produced from one input chunk."""

    chunk_id: int
    created_at: float
    text: str
