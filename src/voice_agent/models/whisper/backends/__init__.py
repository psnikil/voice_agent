"""Concrete backend adapters for whisper transcription."""

from .faster_whisper_parser import FasterWhisperParserBackend
from .openai_whisper_local_parser import OpenAIWhisperLocalParserBackend
from .python_whisper import PythonWhisperBackend

__all__ = [
    "FasterWhisperParserBackend",
    "OpenAIWhisperLocalParserBackend",
    "PythonWhisperBackend",
]
