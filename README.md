# Voice Agent

## Overview

Voice Agent runs a voice-only session: live microphone capture → LangChain Deep Agent orchestration (planning, tools, HITL, subagents) → voice again for the next prompt until you say quit.

### Workflow routing

```text
START -> live_voice -> deep_agent -> live_voice -> ... until quit
```

Current implemented flow:

- **live_voice**: microphone → `faster-whisper` live STT → task text (Press Enter to stop; say `quit` to exit)
- **deep_agent**: `create_deep_agent` with `write_todos`, filesystem/shell tools, Whisper `transcribe_audio`, `ask_user` HITL, and `summary-agent` subagent
- Loop repeats until the voice transcript is `quit` or `q`
- Media normalization to 16 kHz mono PCM WAV where needed
- Unified transcription schemas for downstream agents
- Persisted transcript text under `data/temp/` (file mode)

## Latest Implemented Updates

Since the prior README (summarization + flexible CLI):

- **Source routing**
  - `WorkflowSource` enum: `live_voice` | `local_file`
  - LangGraph `router` node with conditional edges
  - `main.py` flags: `--source`, `--input`, `--stop-key` (and `WHISPER_SOURCE_MODE` env default)
- **Live microphone STT** (`src/voice_agent/models/live_whisper/`)
  - `LiveWhisperProducer`: `sounddevice` mic capture → `numpy` chunks with monotonic `chunk_id`
  - `LiveWhisperConsumer`: `faster_whisper.BatchedInferencePipeline` + VAD, ordered transcript assembly
  - `LiveWhisperSession`: asyncio orchestration with configurable stop key (HITL)
  - Defaults: `base` model, CUDA, `int8_float16` compute type
- **Dependencies**
  - Runtime: `numpy`, `sounddevice`
  - Optional extras: `live` / `whisper_faster` → `faster-whisper`
  - Benchmark extra: `tqdm`, `youtube-transcript-api`, `jiwer`
- **Tests**
  - Workflow routing tests (`tests/workflow/`)
  - Live integration benchmark: `tests/models/live_whisper/test_live_transcription_benchmark.py`
    - Real-time chunk simulation from YouTube audio (no model mocks)
    - Per-chunk end-to-end latency (enqueue → inference complete)
    - `tqdm` producer progress bar
    - Optional grid latency cases (skipped by default)
  - Whisper VRAM/memory tests (`tests/models/whisper/test_memory.py`)
- **Scripts**
  - `scripts/run_default_youtube.sh` → `uv run python main.py --source live_voice`

Earlier features still in place: source preprocessing utilities, Whisper backends (`python`, `faster_whisper`, `openai_whisper_local`, `auto`), benchmark transcript fetch (`tests/scripts/fetch_youtube_truth.py`), summary agent (Ollama `qwen3:14b`).

## Project Layout

```text
voice_agent/
├── main.py
├── pyproject.toml
├── scripts/
│   └── run_default_youtube.sh   # live_voice quick start
├── data/
│   ├── temp/                    # normalized audio + transcripts
│   └── test/                    # benchmark output files
├── src/voice_agent/
│   ├── agent/                   # summary agent
│   ├── models/
│   │   ├── whisper/             # batch file transcription
│   │   └── live_whisper/        # live mic producer/consumer/session
│   ├── workflow/                # LangGraph graph + nodes
│   ├── utils/                   # routing, youtube/file/audio, cleanup, VRAM
│   └── schemas/
└── tests/
    ├── models/
    │   ├── whisper/
    │   └── live_whisper/
    ├── workflow/
    └── scripts/
```

## Tech Stack

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- LangGraph
- LangChain + langchain-community
- OpenAI Whisper (`openai-whisper`)
- Faster-Whisper (`faster-whisper`, optional extra for live voice and `auto` routing)
- NumPy, SoundDevice (mic capture; requires system PortAudio)
- Pydantic + pydantic-settings
- yt-dlp
- Pytest (+ `tqdm` for live benchmark progress)
- Ollama via `langchain-ollama`

## Installation

Core dependencies:

```bash
uv sync
```

Live voice (CUDA batched `faster-whisper`):

```bash
uv sync --extra live
```

Benchmark / integration test extras:

```bash
uv sync --extra benchmark --extra live
```

Linux microphone capture (required for `live_voice`; the Python `sounddevice` wheel alone is not enough):

```bash
sudo apt-get install -y portaudio19-dev libportaudio2
```

Verify mic stack:

```bash
uv run python -c "import sounddevice as sd; print('OK', sd.__version__)"
```

## Configuration

Settings are read from `.env` (see `.env.example`):

```env
WHISPER_BACKEND=python
WHISPER_MODEL=large
WHISPER_DEVICE=cuda
WHISPER_LANGUAGE=
WHISPER_LC_DEVICE=cuda
WHISPER_LC_MODEL=openai/whisper-large-v3
FASTER_WHISPER_MODEL_SIZE=large-v3

LIVE_WHISPER_MODEL=medium
LIVE_WHISPER_DEVICE=cuda
LIVE_WHISPER_COMPUTE_TYPE=int8_float16
LIVE_WHISPER_SAMPLE_RATE=16000
LIVE_WHISPER_CHUNK_SECONDS=1.0
LIVE_WHISPER_QUEUE_MAXSIZE=32
LIVE_WHISPER_CONSUMER_BATCH_SIZE=8
LIVE_WHISPER_CONSUMER_WAIT_SECONDS=0.2
LIVE_WHISPER_STOP_POLL_SECONDS=0.1

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:14b
OLLAMA_TEMPERATURE=0.2

# LangSmith — https://docs.langchain.com/langsmith/trace-with-langchain
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=
LANGSMITH_ENDPOINT=
LANGSMITH_PROJECT=voice-agent
LANGSMITH_WORKSPACE_ID=
LANGCHAIN_CALLBACKS_BACKGROUND=false
```

`configure_langsmith_tracing()` runs at startup (`main.py` and `invoke_workflow`) and copies these values into the process environment so LangChain and Deep Agents traces appear in LangSmith automatically.

### Batch transcription backends (`local_file`)

The file transcription service accepts `SourceAudio` and returns `TranscriptionResult`.

| Backend | Notes |
|--------|--------|
| `python` | Default; `openai-whisper` |
| `faster_whisper` | LangChain `FasterWhisperParser` |
| `openai_whisper_local` | Local transformers path |
| `auto` | Prefer `faster_whisper` when importable |

## Running the Project

Voice session (live mic → deep agent loop until you say quit):

```bash
uv run python main.py
```

Or:

```bash
./scripts/run_default_youtube.sh
```

- Before each recording: type **q** + Enter at the CLI prompt to quit, or press Enter to start speaking.
- Press **Enter** again to stop each voice capture (type **q** + Enter on that line to quit as well).
- Say **quit** or **q** in the voice transcript to end the session.
- Deep-agent history is kept across turns via a shared LangGraph thread plus an explicit session-history block injected into each new voice request; history resets only after quit.
- Sensitive tool calls (shell, file writes, transcription, `ask_user`) pause for CLI approval via HITL middleware.

## Tests

Unit tests (Whisper service):

```bash
PYTHONPATH=src uv run python -m pytest tests/models/whisper/test_settings.py tests/models/whisper/test_normalizer.py tests/models/whisper/test_service.py
```

Workflow, agents, and utilities:

```bash
PYTHONPATH=src uv run python -m pytest tests/workflow/ tests/agent/ tests/utils/test_hitl.py
```

Batch Whisper integration benchmark (CUDA):

```bash
PYTHONPATH=src uv run python -m pytest tests/models/whisper/test_transcription_benchmark.py -s -m integration
```

Live Whisper integration benchmark (real `faster-whisper`, real-time chunk pacing, CUDA):

```bash
PYTHONPATH=src uv run python -m pytest tests/models/live_whisper/test_live_transcription_benchmark.py -s -m integration
```

Prepare ground-truth transcript for live benchmark video (`xzcaW7c98_s`):

```bash
PYTHONPATH=src uv run python tests/scripts/fetch_youtube_truth.py
```

Benchmark result files:

| Test | Output |
|------|--------|
| `tests/models/whisper/test_transcription_benchmark.py` | `data/test/integreation.txt` |
| `tests/models/live_whisper/test_live_transcription_benchmark.py` | `data/test/live_integration.txt` |

Live benchmark reports latency vs audio duration (RTF), WER/CER/token-F1, and average per-chunk end-to-end latency. `test_live_transcription_benchmark_model_comparison` parametrizes `tiny`, `base`, `small`, `medium`, and `large-v2` and writes a comparison table to `data/test/live_integration.txt`. A parametrized grid test for chunk-size tuning exists but is skipped by default.

## Roadmap

- [x] Invoke a LangChain `deep_agent` and interface it through voice (live loop)
- [ ] Add HITL confirmation for agent commands and for paths/YouTube links pasted via CLI
- [ ] Expose and orchestrate tool use for the deep agent (file read, transcription, summarization, etc.)
- [x] Integrate LangSmith for tracing, evaluation, and debugging of agent runs
- [ ] Parse conversations into speaker-attributed output with speaker list
- [ ] Add package CLI command for `run --source ...`
- [ ] Add optional persistence for transcripts and summaries

## Development Notes

- Keep batch speech-to-text behind `models/whisper/` and live mic STT behind `models/live_whisper/`.
- Keep preprocessing and file transcription deterministic for repeatable tests.
- Live benchmark uses real model inference with paced chunk enqueue (mocks mic timing, not the model).
- Keep summarization decoupled from ingestion; only the `local_file` branch runs `summarize`.
