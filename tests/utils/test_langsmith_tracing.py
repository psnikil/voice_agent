from __future__ import annotations

from voice_agent.utils.langsmith_tracing import LangSmithSettings, configure_langsmith_tracing


def test_configure_langsmith_tracing_sets_environment(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test-key")
    monkeypatch.setenv("LANGSMITH_PROJECT", "voice-agent-test")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    monkeypatch.setenv("LANGSMITH_WORKSPACE_ID", "workspace-123")
    monkeypatch.setenv("LANGCHAIN_CALLBACKS_BACKGROUND", "false")

    settings = configure_langsmith_tracing()

    assert isinstance(settings, LangSmithSettings)
    assert settings.langsmith_tracing is True
    assert settings.langsmith_api_key == "ls-test-key"
    assert settings.langsmith_project == "voice-agent-test"

    import os

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "ls-test-key"
    assert os.environ["LANGSMITH_PROJECT"] == "voice-agent-test"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://api.smith.langchain.com"
    assert os.environ["LANGSMITH_WORKSPACE_ID"] == "workspace-123"
    assert os.environ["LANGCHAIN_CALLBACKS_BACKGROUND"] == "false"


def test_configure_langsmith_tracing_clears_empty_optional_values(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "")
    monkeypatch.setenv("LANGSMITH_WORKSPACE_ID", "")

    configure_langsmith_tracing()

    import os

    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert "LANGSMITH_API_KEY" not in os.environ
    assert "LANGSMITH_ENDPOINT" not in os.environ
    assert "LANGSMITH_WORKSPACE_ID" not in os.environ
