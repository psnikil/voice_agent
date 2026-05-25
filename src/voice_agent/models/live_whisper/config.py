"""Configuration for live whisper microphone transcription."""

from __future__ import annotations

from dataclasses import dataclass, field
import os


@dataclass(slots=True)
class LiveWhisperConfig:
    """Runtime settings for live microphone streaming and batched decoding."""

    model_name: str = "medium"
    device: str = "cuda"
    compute_type: str = "int8_float16"
    language: str | None = None
    sample_rate: int = 16_000
    channels: int = 1
    chunk_seconds: float = 1.0
    queue_maxsize: int = 32
    consumer_batch_size: int = 8
    consumer_wait_seconds: float = 0.2
    stop_poll_seconds: float = 0.1
    vad_filter: bool = True
    vad_parameters: dict[str, float] = field(default_factory=dict)

    @property
    def chunk_frames(self) -> int:
        """Number of samples per microphone callback chunk."""
        return int(self.sample_rate * self.chunk_seconds)

    @classmethod
    def from_env(cls) -> LiveWhisperConfig:
        """Build settings from environment variables."""
        return cls(
            model_name=os.getenv("LIVE_WHISPER_MODEL", "medium"),
            device=os.getenv("LIVE_WHISPER_DEVICE", "cuda"),
            compute_type=os.getenv("LIVE_WHISPER_COMPUTE_TYPE", "int8_float16"),
            language=os.getenv("LIVE_WHISPER_LANGUAGE") or None,
            sample_rate=int(os.getenv("LIVE_WHISPER_SAMPLE_RATE", "16000")),
            chunk_seconds=float(os.getenv("LIVE_WHISPER_CHUNK_SECONDS", "1.0")),
            queue_maxsize=int(os.getenv("LIVE_WHISPER_QUEUE_MAXSIZE", "32")),
            consumer_batch_size=int(os.getenv("LIVE_WHISPER_CONSUMER_BATCH_SIZE", "8")),
            consumer_wait_seconds=float(os.getenv("LIVE_WHISPER_CONSUMER_WAIT_SECONDS", "0.2")),
            stop_poll_seconds=float(os.getenv("LIVE_WHISPER_STOP_POLL_SECONDS", "0.1")),
            vad_filter=os.getenv("LIVE_WHISPER_VAD_FILTER", "1") != "0",
        )
