"""Release VRAM allocated by workflow models after a run completes."""

from __future__ import annotations

import gc
import json
import urllib.error
import urllib.request

from voice_agent.agent.config import AgentSettings
from voice_agent.models.whisper.memory import release_whisper_vram


def release_workflow_vram(settings: AgentSettings | None = None) -> list[str]:
    """Release GPU memory used by whisper and Ollama during a workflow run."""

    actions = release_whisper_vram()
    configured_settings = settings or AgentSettings()
    actions.extend(
        _unload_ollama_model(
            model=configured_settings.ollama_model,
            base_url=configured_settings.ollama_base_url,
        )
    )
    gc.collect()
    return actions


def _unload_ollama_model(*, model: str, base_url: str) -> list[str]:
    """Ask the Ollama server to unload the model from VRAM (keep_alive=0)."""

    url = f"{base_url.rstrip('/')}/api/generate"
    payload = json.dumps({"model": model, "prompt": "", "keep_alive": 0}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
    except urllib.error.URLError:
        return []
    return [f"ollama_unload:{model}"]
