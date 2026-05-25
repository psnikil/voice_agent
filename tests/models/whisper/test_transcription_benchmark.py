from __future__ import annotations

from collections.abc import Iterator
import importlib.util
from pathlib import Path
import time

import pytest

from tests.models.whisper.metrics import (
    char_error_rate,
    format_metrics_table,
    token_f1,
    word_error_rate,
)
from voice_agent.models.whisper.config import WhisperSettings
from voice_agent.schemas import SourceAudio, WhisperBackend
from voice_agent.utils.youtube_processing import process_youtube_link

TEST_VIDEO_URL = (
    "https://www.youtube.com/watch?v=xzcaW7c98_s&list=PLvIrGFTu4-9SIwV0Y2JxyD_uMIwNqjD-I"
)
TRANSCRIPT_FIXTURE_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "transcripts" / "xzcaW7c98_s.en.txt"
)
PLACEHOLDER_PREFIX = "[PLACEHOLDER]"
RESULTS_FILE_PATH = Path(__file__).resolve().parents[3] / "data" / "test" / "integreation.txt"

_BENCHMARK_RESULTS: list[dict[str, object]] = []


@pytest.fixture(scope="session")
def youtube_source_audio() -> SourceAudio:
    try:
        return process_youtube_link(TEST_VIDEO_URL)
    except Exception as exc:
        pytest.skip(f"Unable to prepare YouTube source audio: {exc}")


@pytest.fixture(scope="session")
def ground_truth_transcript() -> str:
    if not TRANSCRIPT_FIXTURE_PATH.exists():
        pytest.skip(f"Ground truth transcript fixture is missing: {TRANSCRIPT_FIXTURE_PATH}")

    transcript = TRANSCRIPT_FIXTURE_PATH.read_text(encoding="utf-8").strip()
    if not transcript:
        pytest.skip(f"Ground truth transcript fixture is empty: {TRANSCRIPT_FIXTURE_PATH}")
    if transcript.startswith(PLACEHOLDER_PREFIX):
        pytest.skip(
            "Ground truth fixture is still a placeholder. "
            "Run tests/scripts/fetch_youtube_truth.py to replace it."
        )
    return transcript


@pytest.fixture(scope="module", autouse=True)
def print_benchmark_summary() -> Iterator[None]:
    yield
    if _BENCHMARK_RESULTS:
        summary = format_metrics_table(_BENCHMARK_RESULTS)
        print("\nWhisper benchmark summary:")
        print(summary)
        RESULTS_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_FILE_PATH.write_text(summary + "\n", encoding="utf-8")


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _skip_if_backend_unavailable(backend: WhisperBackend) -> None:
    required_modules: dict[WhisperBackend, tuple[str, ...]] = {
        WhisperBackend.PYTHON: ("whisper",),
        WhisperBackend.FASTER_WHISPER: ("faster_whisper",),
        WhisperBackend.OPENAI_WHISPER_LOCAL: ("torch", "transformers", "librosa"),
    }
    missing = [module for module in required_modules[backend] if not _module_available(module)]
    if missing:
        pytest.skip(f"Skipping {backend.value}: missing optional dependencies {', '.join(missing)}")


def _require_cuda() -> None:
    if not _module_available("torch"):
        pytest.skip("torch is required to verify CUDA execution.")
    import torch

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for this benchmark but is not available.")


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "backend",
    (
        WhisperBackend.PYTHON,
        WhisperBackend.FASTER_WHISPER,
        WhisperBackend.OPENAI_WHISPER_LOCAL,
    ),
    ids=lambda backend: backend.value,
)
def test_transcription_benchmark_against_ground_truth(
    backend: WhisperBackend,
    ground_truth_transcript: str,
    youtube_source_audio: SourceAudio,
) -> None:
    _require_cuda()
    _skip_if_backend_unavailable(backend)

    try:
        from voice_agent.models.whisper.service import WhisperTranscriptionService
    except ImportError as exc:
        pytest.skip(f"Unable to import Whisper service for {backend.value}: {exc}")

    settings = WhisperSettings(
        WHISPER_DEVICE="cuda",
        WHISPER_LC_DEVICE="cuda",
        WHISPER_LC_MODEL="openai/whisper-base",
        FASTER_WHISPER_MODEL_SIZE="base",
    )
    service = WhisperTranscriptionService(
        settings=settings,
        backend_override=backend,
        allow_fallback=False,
    )

    started_at = time.perf_counter()
    result = service.transcribe(youtube_source_audio)
    latency_seconds = time.perf_counter() - started_at

    assert result.backend == backend

    metrics = {
        "backend": backend.value,
        "latency_seconds": latency_seconds,
        "wer": word_error_rate(ground_truth_transcript, result.full_text),
        "cer": char_error_rate(ground_truth_transcript, result.full_text),
        "token_f1": token_f1(ground_truth_transcript, result.full_text),
    }
    assert result.full_text.strip()
    assert metrics["latency_seconds"] >= 0.0
    assert metrics["wer"] >= 0.0
    assert metrics["cer"] >= 0.0
    assert 0.0 <= metrics["token_f1"] <= 1.0
    _BENCHMARK_RESULTS.append(metrics)
