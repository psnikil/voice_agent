"""Human clarification tool for the deep agent."""

from __future__ import annotations

from langchain.tools import tool


@tool
def ask_user(question: str) -> str:
    """Ask the user for missing information such as a file path or YouTube URL."""

    return f"Awaiting user response for: {question}"
