"""Microphone producer that pushes audio chunks into an asyncio queue."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

import numpy as np

_sd_import_error: Exception | None = None
try:
    import sounddevice as sd
except ImportError as exc:
    sd = None
    _sd_import_error = exc
except OSError as exc:
    sd = None
    _sd_import_error = exc

from voice_agent.models.live_whisper.config import LiveWhisperConfig
from voice_agent.models.live_whisper.types import AudioChunk


class LiveWhisperProducer:
    """Capture microphone chunks and publish them to an asyncio queue."""

    def __init__(
        self,
        queue: asyncio.Queue[AudioChunk],
        config: LiveWhisperConfig,
        *,
        time_source: Callable[[], float] = time.monotonic,
    ) -> None:
        self._queue = queue
        self._config = config
        self._time_source = time_source
        self._loop: asyncio.AbstractEventLoop | None = None
        self._next_chunk_id = 0
        self._stream: Any | None = None

    async def start(self) -> None:
        """Start streaming from the default input microphone."""
        if self._stream is not None:
            return
        if sd is None:
            raise RuntimeError(_sounddevice_unavailable_message()) from _sd_import_error

        self._loop = asyncio.get_running_loop()
        self._stream = sd.InputStream(
            samplerate=self._config.sample_rate,
            channels=self._config.channels,
            blocksize=self._config.chunk_frames,
            dtype="float32",
            callback=self._on_audio,
        )
        self._stream.start()

    async def stop(self) -> None:
        """Stop and close the input stream if it is running."""
        stream = self._stream
        self._stream = None
        if stream is None:
            return

        stream.stop()
        stream.close()

    def _on_audio(
        self,
        indata: np.ndarray,
        frames: int,
        callback_time: object,
        status: object,
    ) -> None:
        del frames
        del callback_time
        del status

        loop = self._loop
        if loop is None:
            return

        samples = np.asarray(indata, dtype=np.float32).copy()
        if samples.ndim > 1:
            samples = samples[:, 0]

        chunk = AudioChunk(
            chunk_id=self._next_chunk_id,
            created_at=self._time_source(),
            sample_rate=self._config.sample_rate,
            samples=samples,
        )
        self._next_chunk_id += 1
        loop.call_soon_threadsafe(self._enqueue_chunk, chunk)

    def _enqueue_chunk(self, chunk: AudioChunk) -> None:
        try:
            self._queue.put_nowait(chunk)
        except asyncio.QueueFull:
            pass


def _sounddevice_unavailable_message() -> str:
    if isinstance(_sd_import_error, OSError):
        return (
            "Microphone capture requires the PortAudio system library. "
            "The Python package 'sounddevice' is installed, but PortAudio was not found. "
            "On Debian/Ubuntu install: sudo apt-get install -y portaudio19-dev libportaudio2"
        )
    return (
        "Microphone capture requires the 'sounddevice' package. "
        "Install project deps with: uv sync"
    )
