from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import time
import wave

import numpy as np
import pytest
from tqdm import tqdm

from tests.models.whisper.metrics import (
    char_error_rate,
    format_metrics_table,
    token_f1,
    word_error_rate,
)
from voice_agent.models.live_whisper.config import LiveWhisperConfig
from voice_agent.models.live_whisper.consumer import LiveWhisperConsumer
from voice_agent.models.live_whisper.types import AudioChunk
from voice_agent.schemas import SourceAudio
from voice_agent.utils.audio_conversion import convert_media_to_whisper_audio
from voice_agent.utils.youtube_processing import process_youtube_link

TEST_VIDEO_URL = (
    "https://www.youtube.com/watch?v=xzcaW7c98_s&list=PLvIrGFTu4-9SIwV0Y2JxyD_uMIwNqjD-I"
)
VIDEO_ID = "xzcaW7c98_s"
TRANSCRIPT_FIXTURE_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "transcripts" / f"{VIDEO_ID}.en.txt"
)
PLACEHOLDER_PREFIX = "[PLACEHOLDER]"
RESULTS_FILE_PATH = Path(__file__).resolve().parents[3] / "data" / "test" / "live_integration.txt"
CHUNK_SECONDS = 1.5
DEFAULT_BENCHMARK_MODEL = "medium"
LIVE_WHISPER_MODEL_SIZES: tuple[str, ...] = (
    "tiny",
    "base",
    "small",
    "medium",
    "large-v2",
)

_BENCHMARK_RESULTS: list[dict[str, object]] = []


@dataclass(frozen=True)
class ChunkSpec:
    chunk_id: int
    samples: np.ndarray
    duration_seconds: float


@dataclass(frozen=True)
class GridCase:
    name: str
    chunk_seconds: float
    consumer_batch_size: int
    consumer_wait_seconds: float


GRID_CASES: tuple[GridCase, ...] = (
    GridCase(
        name="chunk_1_0_batch_4_wait_0_1",
        chunk_seconds=1.0,
        consumer_batch_size=4,
        consumer_wait_seconds=0.1,
    ),
    GridCase(
        name="chunk_1_5_batch_8_wait_0_2",
        chunk_seconds=1.5,
        consumer_batch_size=8,
        consumer_wait_seconds=0.2,
    ),
    GridCase(
        name="chunk_2_0_batch_8_wait_0_3",
        chunk_seconds=2.0,
        consumer_batch_size=8,
        consumer_wait_seconds=0.3,
    ),
)


@pytest.fixture(scope="session")
def youtube_source_audio() -> SourceAudio:
    try:
        return process_youtube_link(TEST_VIDEO_URL)
    except Exception as exc:
        pytest.skip(f"Unable to prepare YouTube source audio: {exc}")


@pytest.fixture(scope="session")
def ground_truth_transcript() -> str:
    if not TRANSCRIPT_FIXTURE_PATH.exists():
        pytest.skip(
            "Ground truth transcript fixture is missing. "
            "Run tests/scripts/fetch_youtube_truth.py first."
        )

    transcript = TRANSCRIPT_FIXTURE_PATH.read_text(encoding="utf-8").strip()
    if not transcript:
        pytest.skip(f"Ground truth transcript fixture is empty: {TRANSCRIPT_FIXTURE_PATH}")
    if transcript.startswith(PLACEHOLDER_PREFIX):
        pytest.skip(
            "Ground truth transcript fixture is still a placeholder. "
            "Run tests/scripts/fetch_youtube_truth.py to replace it."
        )
    return transcript


@pytest.fixture(scope="module", autouse=True)
def print_benchmark_summary() -> Iterator[None]:
    yield
    if _BENCHMARK_RESULTS:
        summary = format_metrics_table(_BENCHMARK_RESULTS)
        print("\nLive Whisper benchmark summary:")
        print(summary)
        RESULTS_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_FILE_PATH.write_text(summary + "\n", encoding="utf-8")


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _skip_if_benchmark_unavailable() -> None:
    required_modules = ("faster_whisper", "torch", "yt_dlp", "numpy", "tqdm")
    missing = [module for module in required_modules if not _module_available(module)]
    if missing:
        pytest.skip(f"Missing optional dependencies: {', '.join(missing)}")


def _skip_if_cuda_unavailable() -> None:
    if not _module_available("torch"):
        pytest.skip("torch is required to verify CUDA execution.")

    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for this benchmark but is not available.")


def _prepare_chunkable_wav(source_audio: SourceAudio, output_dir: Path) -> Path:
    source_path = Path(source_audio.normalized_audio_path)
    if source_path.suffix.lower() == ".wav":
        return source_path

    output_path = output_dir / f"{source_path.stem}_for_live.wav"
    try:
        return convert_media_to_whisper_audio(source_path, output_path=output_path)
    except RuntimeError as exc:
        pytest.skip(f"Unable to convert source media to WAV for chunking: {exc}")


def _split_wav_chunks(wav_path: Path, chunk_seconds: float) -> list[ChunkSpec]:
    chunks: list[ChunkSpec] = []
    with wave.open(str(wav_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_rate = wav_file.getframerate()
        bytes_per_frame = channels * sample_width
        chunk_frames = max(1, int(chunk_seconds * frame_rate))
        chunk_bytes = chunk_frames * bytes_per_frame
        chunk_index = 0

        while True:
            raw_chunk = wav_file.readframes(chunk_frames)
            if not raw_chunk:
                break

            duration_seconds = len(raw_chunk) / (bytes_per_frame * frame_rate)
            samples = _bytes_to_mono_float32_samples(
                raw_chunk=raw_chunk,
                sample_width=sample_width,
                channels=channels,
            )
            if duration_seconds > 0 and samples.size > 0:
                chunks.append(
                    ChunkSpec(
                        chunk_id=chunk_index,
                        samples=samples,
                        duration_seconds=duration_seconds,
                    )
                )
            chunk_index += 1

        if chunk_bytes <= 0:
            raise AssertionError("Chunk sizing produced non-positive bytes.")

    if not chunks:
        raise AssertionError("No chunks were produced from prepared WAV audio.")
    return chunks


def _bytes_to_mono_float32_samples(
    *, raw_chunk: bytes, sample_width: int, channels: int
) -> np.ndarray:
    if sample_width == 1:
        data = np.frombuffer(raw_chunk, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw_chunk, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(raw_chunk, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise AssertionError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        reshaped = data.reshape(-1, channels)
        data = reshaped[:, 0]
    return np.ascontiguousarray(data, dtype=np.float32)


async def _enqueue_chunks_in_realtime(
    queue: asyncio.Queue[AudioChunk], chunks: list[ChunkSpec], sample_rate: int
) -> dict[int, float]:
    enqueue_times: dict[int, float] = {}
    producer_progress = tqdm(
        total=len(chunks),
        desc="live_benchmark_producer",
        unit="chunk",
    )
    try:
        for chunk in chunks:
            enqueued_at = time.perf_counter()
            await queue.put(
                AudioChunk(
                    chunk_id=chunk.chunk_id,
                    created_at=time.monotonic(),
                    sample_rate=sample_rate,
                    samples=chunk.samples,
                )
            )
            enqueue_times[chunk.chunk_id] = enqueued_at
            producer_progress.update(1)
            await asyncio.sleep(chunk.duration_seconds)
    finally:
        producer_progress.close()
    return enqueue_times


async def _consume_with_chunk_timing(
    consumer: LiveWhisperConsumer,
    stop_event: asyncio.Event,
) -> tuple[str, dict[int, float]]:
    pending_text: dict[int, str] = {}
    ordered_parts: list[str] = []
    completion_times: dict[int, float] = {}
    next_chunk_id = 0

    while True:
        batch = await consumer._collect_batch(stop_event)
        if not batch:
            if stop_event.is_set() and consumer._queue.empty():
                break
            continue

        transcribed = await asyncio.to_thread(consumer._transcribe_batch, batch)
        batch_completed_at = time.perf_counter()
        for item in transcribed:
            pending_text[item.chunk_id] = item.text
        for chunk in batch:
            completion_times[chunk.chunk_id] = batch_completed_at
            consumer._queue.task_done()

        while next_chunk_id in pending_text:
            text = pending_text.pop(next_chunk_id).strip()
            if text:
                ordered_parts.append(text)
            next_chunk_id += 1

    return " ".join(ordered_parts).strip(), completion_times


async def _run_live_pipeline_benchmark(
    chunks: list[ChunkSpec],
    config: LiveWhisperConfig,
) -> tuple[str, float, float, int]:
    queue: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=config.queue_maxsize)
    stop_event = asyncio.Event()
    consumer = LiveWhisperConsumer(queue=queue, config=config)

    producer_task = asyncio.create_task(
        _enqueue_chunks_in_realtime(
            queue=queue,
            chunks=chunks,
            sample_rate=config.sample_rate,
        )
    )

    started_at = time.perf_counter()
    try:
        consumer_task = asyncio.create_task(_consume_with_chunk_timing(consumer, stop_event))
        enqueue_times = await producer_task
        stop_event.set()
        transcript, completion_times = await consumer_task
    finally:
        stop_event.set()
        if not producer_task.done():
            await producer_task

    elapsed = time.perf_counter() - started_at
    chunk_latencies = [
        completion_times[chunk_id] - enqueue_time
        for chunk_id, enqueue_time in enqueue_times.items()
        if chunk_id in completion_times
    ]
    if not chunk_latencies:
        raise AssertionError("Expected at least one chunk latency measurement.")
    average_chunk_latency = sum(chunk_latencies) / len(chunk_latencies)
    return transcript, elapsed, average_chunk_latency, len(chunk_latencies)


def _run_case(
    *,
    tmp_path: Path,
    youtube_source_audio: SourceAudio,
    ground_truth_transcript: str,
    case: GridCase,
    model_name: str,
    include_summary: bool,
) -> dict[str, object]:
    prepared_wav = _prepare_chunkable_wav(youtube_source_audio, tmp_path)
    chunks = _split_wav_chunks(prepared_wav, case.chunk_seconds)
    total_audio_seconds = sum(chunk.duration_seconds for chunk in chunks)
    assert total_audio_seconds > 0.0

    config = LiveWhisperConfig(
        model_name=model_name,
        device="cuda",
        compute_type="int8_float16",
        sample_rate=16_000,
        chunk_seconds=case.chunk_seconds,
        consumer_batch_size=case.consumer_batch_size,
        consumer_wait_seconds=case.consumer_wait_seconds,
    )

    predicted_transcript, latency_seconds, average_chunk_latency, measured_chunks = asyncio.run(
        _run_live_pipeline_benchmark(chunks=chunks, config=config)
    )

    assert predicted_transcript
    assert measured_chunks > 0
    metrics: dict[str, object] = {
        "backend": f"live_whisper_{model_name}_{case.name}",
        "model_name": model_name,
        "latency_seconds": latency_seconds,
        "audio_seconds": total_audio_seconds,
        "rtf_total": latency_seconds / total_audio_seconds,
        "avg_chunk_e2e_latency_seconds": average_chunk_latency,
        "measured_chunks": measured_chunks,
        "wer": word_error_rate(ground_truth_transcript, predicted_transcript),
        "cer": char_error_rate(ground_truth_transcript, predicted_transcript),
        "token_f1": token_f1(ground_truth_transcript, predicted_transcript),
    }
    assert metrics["latency_seconds"] >= 0.0
    assert metrics["audio_seconds"] > 0.0
    assert metrics["rtf_total"] >= 0.0
    assert metrics["avg_chunk_e2e_latency_seconds"] >= 0.0
    assert metrics["wer"] >= 0.0
    assert metrics["cer"] >= 0.0
    assert 0.0 <= metrics["token_f1"] <= 1.0
    if include_summary:
        _BENCHMARK_RESULTS.append(metrics)
    return metrics


@pytest.mark.integration
@pytest.mark.slow
def test_live_transcription_benchmark_realtime_chunks(
    tmp_path: Path,
    youtube_source_audio: SourceAudio,
    ground_truth_transcript: str,
) -> None:
    _skip_if_benchmark_unavailable()
    _skip_if_cuda_unavailable()

    metrics = _run_case(
        tmp_path=tmp_path,
        youtube_source_audio=youtube_source_audio,
        ground_truth_transcript=ground_truth_transcript,
        case=GridCase(
            name="benchmark_default",
            chunk_seconds=CHUNK_SECONDS,
            consumer_batch_size=8,
            consumer_wait_seconds=0.2,
        ),
        model_name=DEFAULT_BENCHMARK_MODEL,
        include_summary=True,
    )
    print(
        "Average chunk E2E latency: "
        f"{float(metrics['avg_chunk_e2e_latency_seconds']):.3f}s "
        f"across {int(metrics['measured_chunks'])} chunks"
    )


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("model_name", LIVE_WHISPER_MODEL_SIZES, ids=lambda name: name)
def test_live_transcription_benchmark_model_comparison(
    tmp_path: Path,
    youtube_source_audio: SourceAudio,
    ground_truth_transcript: str,
    model_name: str,
) -> None:
    _skip_if_benchmark_unavailable()
    _skip_if_cuda_unavailable()

    metrics = _run_case(
        tmp_path=tmp_path,
        youtube_source_audio=youtube_source_audio,
        ground_truth_transcript=ground_truth_transcript,
        case=GridCase(
            name="model_comparison",
            chunk_seconds=CHUNK_SECONDS,
            consumer_batch_size=8,
            consumer_wait_seconds=0.2,
        ),
        model_name=model_name,
        include_summary=True,
    )
    print(
        f"Model {model_name}: RTF={float(metrics['rtf_total']):.3f} "
        f"WER={float(metrics['wer']):.3f} "
        f"avg_chunk_latency={float(metrics['avg_chunk_e2e_latency_seconds']):.3f}s"
    )


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skip(reason="Grid latency benchmark scaffold only; do not run by default.")
@pytest.mark.parametrize("case", GRID_CASES, ids=lambda case: case.name)
def test_live_transcription_chunk_latency_grid_template(
    tmp_path: Path,
    youtube_source_audio: SourceAudio,
    ground_truth_transcript: str,
    case: GridCase,
) -> None:
    _skip_if_benchmark_unavailable()
    _skip_if_cuda_unavailable()
    _run_case(
        tmp_path=tmp_path,
        youtube_source_audio=youtube_source_audio,
        ground_truth_transcript=ground_truth_transcript,
        case=case,
        model_name=DEFAULT_BENCHMARK_MODEL,
        include_summary=False,
    )
