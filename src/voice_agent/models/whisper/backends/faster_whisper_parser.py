"""LangChain FasterWhisperParser backend implementation."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.document_loaders.blob_loaders import Blob
from langchain_community.document_loaders.parsers.audio import FasterWhisperParser

from voice_agent.models.whisper.config import WhisperSettings
from voice_agent.models.whisper.normalizer import from_faster_whisper_docs
from voice_agent.schemas import SourceAudio, TranscriptionResult, WhisperBackend


class FasterWhisperParserBackend:
    """Transcribe audio using `langchain_community` FasterWhisperParser."""

    backend = WhisperBackend.FASTER_WHISPER

    def __init__(self, settings: WhisperSettings) -> None:
        self._settings = settings

    def transcribe(self, source_audio: SourceAudio) -> TranscriptionResult:
        input_path = Path(source_audio.normalized_audio_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Normalized audio path does not exist: {input_path}")

        resolved_device = _resolve_faster_device(self._settings.whisper_lc_device)
        if resolved_device == "cuda":
            _configure_cuda_runtime_libraries()
        parser = FasterWhisperParser(
            device=resolved_device,
            model_size=self._settings.faster_whisper_model_size,
        )
        blob = Blob.from_path(str(input_path)).model_copy(update={"source": source_audio.source_input})
        docs = list(parser.lazy_parse(blob))
        model_name = self._settings.faster_whisper_model_size or "auto"
        return from_faster_whisper_docs(source_audio, model_name=model_name, docs=docs)


def _resolve_faster_device(raw_device: str) -> str:
    if raw_device in {"cpu", "cuda"}:
        return raw_device
    return "cuda"


def _configure_cuda_runtime_libraries() -> None:
    """Expose pip-installed CUDA runtime libraries to dynamic linker."""
    candidate_dirs: list[str] = []
    for module_name in ("nvidia.cublas.lib", "nvidia.cudnn.lib"):
        try:
            module = __import__(module_name, fromlist=["__path__"])
        except ImportError:
            continue
        module_paths = getattr(module, "__path__", [])
        candidate_dirs.extend(str(path) for path in module_paths)

    if not candidate_dirs:
        return

    current = os.environ.get("LD_LIBRARY_PATH", "")
    current_parts = [entry for entry in current.split(":") if entry]
    merged = candidate_dirs + current_parts
    deduped: list[str] = []
    for entry in merged:
        if entry not in deduped:
            deduped.append(entry)
    os.environ["LD_LIBRARY_PATH"] = ":".join(deduped)
