"""LangChain OpenAIWhisperParserLocal backend implementation."""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders.blob_loaders import Blob
from langchain_community.document_loaders.parsers.audio import OpenAIWhisperParserLocal

from voice_agent.models.whisper.config import WhisperSettings
from voice_agent.models.whisper.normalizer import from_openai_whisper_local
from voice_agent.schemas import SourceAudio, TranscriptionResult, WhisperBackend


class OpenAIWhisperLocalParserBackend:
    """Transcribe audio using langchain's OpenAIWhisperParserLocal."""

    backend = WhisperBackend.OPENAI_WHISPER_LOCAL

    def __init__(self, settings: WhisperSettings) -> None:
        self._settings = settings

    def transcribe(self, source_audio: SourceAudio) -> TranscriptionResult:
        input_path = Path(source_audio.normalized_audio_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Normalized audio path does not exist: {input_path}")

        parser = OpenAIWhisperParserLocal(
            device=_resolve_local_device(self._settings.whisper_lc_device),
            lang_model=self._settings.whisper_lc_model,
        )
        blob = Blob.from_path(str(input_path)).model_copy(update={"source": source_audio.source_input})
        docs = list(parser.lazy_parse(blob))
        model_name = self._settings.whisper_lc_model or "openai/whisper-auto"
        return from_openai_whisper_local(source_audio, model_name=model_name, docs=docs)


def _resolve_local_device(raw_device: str) -> str:
    if raw_device == "cpu":
        return "cpu"
    # parser expects "0" GPU id-style value when using CUDA
    return "0"
