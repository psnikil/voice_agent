from __future__ import annotations

from unittest.mock import MagicMock, patch

from voice_agent.agent.config import AgentSettings
from voice_agent.utils.model_memory import release_workflow_vram


def test_release_workflow_vram_combines_whisper_and_ollama_actions() -> None:
    settings = AgentSettings(OLLAMA_MODEL="qwen3:14b", OLLAMA_BASE_URL="http://localhost:11434")

    with (
        patch(
            "voice_agent.utils.model_memory.release_whisper_vram",
            return_value=["whisper_python_model_released", "torch.cuda.empty_cache"],
        ) as release_whisper,
        patch(
            "voice_agent.utils.model_memory._unload_ollama_model",
            return_value=["ollama_unload:qwen3:14b"],
        ) as unload_ollama,
    ):
        actions = release_workflow_vram(settings=settings)

    assert actions == [
        "whisper_python_model_released",
        "torch.cuda.empty_cache",
        "ollama_unload:qwen3:14b",
    ]
    release_whisper.assert_called_once_with()
    unload_ollama.assert_called_once_with(
        model="qwen3:14b",
        base_url="http://localhost:11434",
    )


def test_unload_ollama_model_posts_keep_alive_zero() -> None:
    from voice_agent.utils import model_memory

    response = MagicMock()
    response.read.return_value = b"{}"
    with patch("urllib.request.urlopen", return_value=MagicMock(__enter__=lambda s: response, __exit__=lambda *a: None)) as urlopen:
        actions = model_memory._unload_ollama_model(model="qwen3:14b", base_url="http://localhost:11434")

    assert actions == ["ollama_unload:qwen3:14b"]
    request = urlopen.call_args.args[0]
    assert request.full_url == "http://localhost:11434/api/generate"
    payload = request.data.decode("utf-8")
    assert '"keep_alive": 0' in payload
    assert '"model": "qwen3:14b"' in payload
