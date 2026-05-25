# Voice Agent

## Overview

Voice Agent preprocesses YouTube or local media into Whisper-compatible audio, transcribes it through a backend-agnostic Whisper abstraction, and produces a structured summary through a LangGraph workflow.

Current implemented flow:

- YouTube URL or local file input
- Media normalization to Whisper-compatible audio
- Transcription with selectable Whisper backends
- Unified transcription output schema for downstream agents
- Persisted transcript text in `data/temp/`
- Structured summary agent with `summary`, `key_points`, and `extra_information`

## Latest Implemented Updates

- Added source preprocessing utilities:
  - `src/voice_agent/utils/youtube_processing.py`
  - `src/voice_agent/utils/file_processing.py`
  - `src/voice_agent/utils/audio_conversion.py`
- Added normalized source schema and transcription schemas:
  - `SourceAudio`
  - `TranscriptSegment`
  - `TranscriptionResult`
  - `WhisperBackend`
- Added Whisper abstraction in `src/voice_agent/models/whisper/` with:
  - Python `openai-whisper` backend (default)
  - LangChain `FasterWhisperParser` backend
  - LangChain `OpenAIWhisperParserLocal` backend
  - service-level backend selection and optional fallback
- Added `.env`-driven model settings via `pydantic-settings`
- Added benchmark + validation tests under `tests/models/whisper/`
- Added benchmark transcript fetch script:
  - `tests/scripts/fetch_youtube_truth.py`
- Added benchmark output persistence:
  - `data/test/integreation.txt`
- Added LangGraph two-node workflow:
  - `transcribe` node for source processing, transcription, and transcript persistence
  - `summarize` node for agent-driven structured summary generation
- Added summary agent powered by Ollama `qwen3:14b` using LangChain `create_agent` + `ReadFileTool`

## Project Layout

```text
voice_agent/
├── main.py
├── pyproject.toml
├── README.md
├── data/
│   ├── temp/          # normalized/generated audio assets
│   └── test/          # benchmark result output files
├── src/
│   └── voice_agent/
│       ├── agent/
│       ├── models/
│       │   └── whisper/
│       ├── tools/
│       ├── workflow/
│       ├── utils/
│       └── schemas/
└── tests/
    └── models/
        └── whisper/
```

## Tech Stack

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- LangChain + langchain-community
- OpenAI Whisper (`openai-whisper`)
- Pydantic + pydantic-settings
- yt-dlp
- Pytest
- Ollama via `langchain-ollama`

## Transcription Backends

The transcription service accepts `SourceAudio` and returns `TranscriptionResult`.

Backends:

- `python` (default)
- `faster_whisper`
- `openai_whisper_local`
- `auto` (resolve by availability checks)

Configuration is read from `.env`:

```env
WHISPER_BACKEND=python
WHISPER_MODEL=base
WHISPER_DEVICE=cuda
WHISPER_LANGUAGE=
WHISPER_LC_DEVICE=cuda
WHISPER_LC_MODEL=openai/whisper-base
FASTER_WHISPER_MODEL_SIZE=base
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:14b
OLLAMA_TEMPERATURE=0.2
```

## Running the Project

Run the default workflow (YouTube input):

```bash
uv run python main.py
```

Or use the helper script:

```bash
./scripts/run_default_youtube.sh
```

Run with a custom YouTube link:

```bash
uv run python main.py --input "https://www.youtube.com/watch?v=xzcaW7c98_s"
```

Run with a local media file:

```bash
uv run python main.py --input "/absolute/path/to/media.mp4"
```

## Tests

Unit tests:

```bash
PYTHONPATH=src uv run python -m pytest tests/models/whisper/test_settings.py tests/models/whisper/test_normalizer.py tests/models/whisper/test_service.py
```

Workflow and summary agent tests:

```bash
PYTHONPATH=src uv run python -m pytest tests/workflow/test_graph.py tests/workflow/test_nodes.py tests/agent/test_summary_agent.py
```

Integration benchmark:

```bash
PYTHONPATH=src uv run python -m pytest tests/models/whisper/test_transcription_benchmark.py -s -m integration
```

The benchmark writes metrics to:

- `data/test/integreation.txt`

## Roadmap

- [x] Add summarization agent implementation and structured summary outputs
- [ ] Parse conversations into speaker-attributed output with speaker list
- [ ] Add live speech-to-text input from user microphone
- [ ] Add package CLI command for `run --source ...`
- [ ] Add optional persistence for transcripts and summaries

## Development Notes

- Keep speech-to-text access behind a backend abstraction to swap providers safely.
- Keep preprocessing and transcription deterministic for repeatable tests.
- Keep downstream summarization/agent logic decoupled from ingestion/transcription.
