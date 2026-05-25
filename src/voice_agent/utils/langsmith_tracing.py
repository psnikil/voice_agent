"""LangSmith tracing configuration loaded from environment."""

from __future__ import annotations

import os

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LangSmithSettings(BaseSettings):
    """LangSmith / LangChain tracing settings from `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    langsmith_api_key: str | None = Field(default=None, alias="LANGSMITH_API_KEY")
    langsmith_endpoint: str | None = Field(default=None, alias="LANGSMITH_ENDPOINT")
    langsmith_project: str = Field(default="voice-agent", alias="LANGSMITH_PROJECT")
    langsmith_workspace_id: str | None = Field(default=None, alias="LANGSMITH_WORKSPACE_ID")
    langchain_callbacks_background: bool = Field(
        default=False,
        alias="LANGCHAIN_CALLBACKS_BACKGROUND",
    )


def configure_langsmith_tracing() -> LangSmithSettings:
    """Apply LangSmith environment variables so LangChain and Deep Agents trace runs."""

    settings = LangSmithSettings()
    _set_env("LANGSMITH_TRACING", "true" if settings.langsmith_tracing else "false")
    _set_env("LANGSMITH_API_KEY", settings.langsmith_api_key)
    _set_env("LANGSMITH_ENDPOINT", settings.langsmith_endpoint)
    _set_env("LANGSMITH_PROJECT", settings.langsmith_project)
    _set_env("LANGSMITH_WORKSPACE_ID", settings.langsmith_workspace_id)
    _set_env(
        "LANGCHAIN_CALLBACKS_BACKGROUND",
        "true" if settings.langchain_callbacks_background else "false",
    )
    return settings


def _set_env(name: str, value: str | None) -> None:
    if value is None or value == "":
        os.environ.pop(name, None)
        return
    os.environ[name] = value
