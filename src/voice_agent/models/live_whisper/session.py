"""High-level live whisper session orchestration."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from voice_agent.models.live_whisper.config import LiveWhisperConfig
from voice_agent.models.live_whisper.consumer import LiveWhisperConsumer
from voice_agent.models.live_whisper.producer import LiveWhisperProducer
from voice_agent.models.live_whisper.types import AudioChunk


class LiveWhisperSession:
    """Orchestrates microphone capture and batched faster-whisper decoding."""

    def __init__(
        self,
        config: LiveWhisperConfig | None = None,
        *,
        stop_event: asyncio.Event | None = None,
        stop_signal: Callable[[], bool] | None = None,
    ) -> None:
        self._config = config or LiveWhisperConfig()
        self._queue: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=self._config.queue_maxsize)
        self._stop_event = stop_event or asyncio.Event()
        self._stop_signal = stop_signal
        self._producer = LiveWhisperProducer(queue=self._queue, config=self._config)
        self._consumer = LiveWhisperConsumer(queue=self._queue, config=self._config)

    async def run(self, *, on_text: Callable[[str], None] | None = None) -> str:
        """Start producer/consumer and return final contiguous transcript."""
        signal_task: asyncio.Task[None] | None = None
        if self._stop_signal is not None:
            signal_task = asyncio.create_task(self._watch_stop_signal())

        await self._producer.start()
        try:
            return await self._consumer.run(self._stop_event, on_text=on_text)
        finally:
            self._stop_event.set()
            await self._producer.stop()
            if signal_task is not None:
                signal_task.cancel()
                try:
                    await signal_task
                except asyncio.CancelledError:
                    pass

    def request_stop(self) -> None:
        """Allow callers to stop a running session manually."""
        self._stop_event.set()

    async def _watch_stop_signal(self) -> None:
        while not self._stop_event.is_set():
            if self._stop_signal is not None and self._stop_signal():
                self._stop_event.set()
                return
            await asyncio.sleep(self._config.stop_poll_seconds)
