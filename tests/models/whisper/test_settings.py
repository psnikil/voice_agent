from __future__ import annotations

from voice_agent.models.whisper.config import WhisperSettings
from voice_agent.schemas import WhisperBackend


def test_settings_default_backend_is_python() -> None:
    settings = WhisperSettings()
    assert settings.whisper_backend == WhisperBackend.PYTHON
