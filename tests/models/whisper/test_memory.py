from __future__ import annotations

from unittest.mock import MagicMock, patch

from voice_agent.models.whisper.backends.python_whisper import PythonWhisperBackend
from voice_agent.models.whisper.config import WhisperSettings
from voice_agent.models.whisper.memory import register_backend, release_whisper_vram


def test_python_whisper_backend_release_vram_clears_model() -> None:
    backend = PythonWhisperBackend(WhisperSettings())
    mock_model = MagicMock()
    backend._model = mock_model

    with patch("voice_agent.models.whisper.memory._release_torch_cuda_cache", return_value=["torch.cuda.empty_cache"]):
        actions = backend.release_vram()

    assert backend._model is None
    assert actions == ["whisper_python_model_released"]
    mock_model.to.assert_called_once_with("cpu")


def test_release_whisper_vram_invokes_registered_backends() -> None:
    backend = MagicMock()
    backend.release_vram.return_value = ["custom_release"]
    register_backend(backend)

    with patch(
        "voice_agent.models.whisper.memory._release_torch_cuda_cache",
        return_value=["torch.cuda.empty_cache"],
    ):
        actions = release_whisper_vram()

    assert "custom_release" in actions
    assert "torch.cuda.empty_cache" in actions
    backend.release_vram.assert_called_once()
