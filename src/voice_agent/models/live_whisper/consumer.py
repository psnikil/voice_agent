"""Queue consumer that transcribes microphone chunks with faster-whisper."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

try:
    from faster_whisper import BatchedInferencePipeline, WhisperModel
except ImportError:
    BatchedInferencePipeline = None
    WhisperModel = None

from voice_agent.models.live_whisper.config import LiveWhisperConfig
from voice_agent.models.live_whisper.types import AudioChunk, TranscribedChunk


class LiveWhisperConsumer:
    """Batch queue chunks, decode them, and emit ordered text."""

    def __init__(self, queue: asyncio.Queue[AudioChunk], config: LiveWhisperConfig) -> None:
        self._queue = queue
        self._config = config
        self._pipeline: Any | None = None

    async def run(
        self,
        stop_event: asyncio.Event,
        *,
        on_text: Callable[[str], None] | None = None,
    ) -> str:
        """Drain queue chunks until stop is requested, preserving chunk order."""
        pending_text: dict[int, str] = {}
        ordered_parts: list[str] = []
        next_chunk_id = 0

        while True:
            batch = await self._collect_batch(stop_event)
            if not batch:
                if stop_event.is_set() and self._queue.empty():
                    break
                continue

            transcribed = await asyncio.to_thread(self._transcribe_batch, batch)
            for item in transcribed:
                pending_text[item.chunk_id] = item.text

            for chunk in batch:
                self._queue.task_done()

            while next_chunk_id in pending_text:
                text = pending_text.pop(next_chunk_id).strip()
                if text:
                    ordered_parts.append(text)
                    if on_text is not None:
                        on_text(text)
                next_chunk_id += 1

        return " ".join(ordered_parts).strip()

    async def _collect_batch(self, stop_event: asyncio.Event) -> list[AudioChunk]:
        batch: list[AudioChunk] = []
        while len(batch) < self._config.consumer_batch_size:
            if stop_event.is_set() and self._queue.empty():
                break
            try:
                chunk = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=self._config.consumer_wait_seconds,
                )
            except asyncio.TimeoutError:
                break
            batch.append(chunk)
        return batch

    def _transcribe_batch(self, batch: list[AudioChunk]) -> list[TranscribedChunk]:
        pipeline = self._get_pipeline()
        transcribed: list[TranscribedChunk] = []
        for chunk in batch:
            segments, _ = pipeline.transcribe(
                audio=chunk.samples,
                batch_size=self._config.consumer_batch_size,
                language=self._config.language,
                vad_filter=self._config.vad_filter,
                vad_parameters=self._config.vad_parameters or None,
            )
            text = "".join(segment.text for segment in segments).strip()
            transcribed.append(
                TranscribedChunk(
                    chunk_id=chunk.chunk_id,
                    created_at=chunk.created_at,
                    text=text,
                )
            )
        return transcribed

    def _get_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        if WhisperModel is None or BatchedInferencePipeline is None:
            raise ImportError("faster-whisper package is required for live transcription.")

        model = WhisperModel(
            self._config.model_name,
            device=self._config.device,
            compute_type=self._config.compute_type,
        )
        self._pipeline = BatchedInferencePipeline(model=model)
        return self._pipeline
