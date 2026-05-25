# Voice Agent

## Overview

Voice Agent is a Python project that converts audio content into structured summaries.  
The current scope supports:

- YouTube links
- Local `.mp3` files
- Local `.wav` files

Audio is transcribed with OpenAI Whisper served through Ollama (`/api`) and then passed to a summarization agent built with LangChain.

## Capabilities

- Ingest audio from a YouTube URL or local audio file
- Transcribe audio to text with timestamps using Whisper
- Summarize transcript with an agent-based workflow
- Return a structured summary format for downstream use

## Tech Stack

- Python
- [uv](https://docs.astral.sh/uv/)
- LangChain
- Whisper (via Ollama API)
- `langchain-ollama`

## High-Level Architecture

The project is organized around clear abstractions so each part can evolve independently.

```text
voice_agent/
├── main.py
├── pyproject.toml
├── README.md
└── src/
    └── voice_agent/
        ├── agent/          # Summarization agent abstraction and implementations
        ├── models/         # Speech-to-text model abstraction (Whisper via Ollama)
        ├── tools/          # Agent programmatic tools (LangChain-compatible tools/actions)
        ├── workflow/       # End-to-end orchestration pipeline
        ├── utils/          # Shared helpers and adapters (YouTube ingestion, audio loading, I/O, formatting, validation, logging)
        └── schemas/        # Structured output schemas for transcript and summary
```

## Workflow

1. Input is received as either:
   - YouTube URL, or
   - local `.wav` / `.mp3` path
2. Audio is extracted/loaded and normalized
3. Whisper model is called through Ollama API
4. Timestamped transcript is generated
5. Transcript is passed to summarization agent
6. Structured summary is returned

## Installation

### Prerequisites

- Python `3.13+`
- `uv` installed
- Ollama running locally
- Whisper model pulled in Ollama

### Setup

```bash
git clone <your-repo-url>
cd voice_agent
uv sync
```

Install missing libraries if needed:

```bash
uv add langchain langchain-ollama openai-whisper yt-dlp pydantic
```

## Running the Project

Current entrypoint:

```bash
uv run python main.py
```

Recommended future CLI shape:

```bash
uv run python -m voice_agent run --source "https://youtube.com/..."
uv run python -m voice_agent run --source "./sample.wav"
```
> TODO: Replace with the actual output shape
## Output Shape (Example)

```json
{
  "title": "Episode / Video title",
  "high_level_summary": "One paragraph summary",
  "key_points": [
    "Point 1",
    "Point 2"
  ],
  "action_items": [
    "Action item 1"
  ],
  "timestamped_sections": [
    {
      "start": "00:01:12",
      "end": "00:03:48",
      "topic": "Main discussion topic",
      "summary": "Section summary"
    }
  ]
}
```

## Roadmap

- [ ] Implement project folder structure under `src/voice_agent/`
- [ ] Add Whisper service abstraction with Ollama `/api` integration
- [ ] Add YouTube/audio ingestion utilities under `utils/`
- [ ] Add transcript schema including timestamps
- [ ] Add summarization agent with structured output parser
- [ ] Add CLI command for `run --source ...`
- [ ] Add tests for workflow and adapters
- [ ] Add optional persistence for transcripts and summaries

## Development Notes

- Keep speech-to-text model access behind an interface to swap providers later
- Keep summarization logic agent-specific and independent from ingestion code
- Keep workflow orchestration thin and deterministic for easier testing
