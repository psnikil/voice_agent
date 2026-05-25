"""Environment-backed settings for whisper transcription."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from voice_agent.schemas import WhisperBackend


class WhisperSettings(BaseSettings):
    """Configures whisper backend preference and backend-specific options."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    whisper_backend: WhisperBackend = Field(default=WhisperBackend.PYTHON, alias="WHISPER_BACKEND")
    whisper_model: str = Field(default="large", alias="WHISPER_MODEL")
    whisper_device: str = Field(default="cpu", alias="WHISPER_DEVICE")
    whisper_language: str | None = Field(default=None, alias="WHISPER_LANGUAGE")
    whisper_lc_device: str = Field(default="auto", alias="WHISPER_LC_DEVICE")
    whisper_lc_model: str | None = Field(default=None, alias="WHISPER_LC_MODEL")
    faster_whisper_model_size: str | None = Field(
        default=None,
        alias="FASTER_WHISPER_MODEL_SIZE",
    )
