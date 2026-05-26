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
- Media normalization to 16 kHz mono PCM WAV where needed (batch/tool paths)
- Unified transcription schemas for downstream agents
- Transcripts from batch/tool runs can be persisted under `data/temp/`

## Latest Implemented Updates

### Deep agent voice session (since live-voice-only routing)

From the deep-agent refactor (`main.py`, `workflow/`, `agent/`):

- **Voice-only entrypoint** — `uv run python main.py` (no `--source` / `--input` CLI flags on the graph)
- **LangGraph loop** — `live_voice` ↔ `deep_agent` until quit; `WorkflowState` carries `task`, `turn_summary`, `deep_agent_thread_id`, `deep_agent_last_output`
- **Deep agent** (`src/voice_agent/agent/deep_agent.py`)
  - `create_deep_agent` + Ollama (`qwen3:14b` default)
  - Tools: `transcribe_audio`, `ask_user`; built-ins: `write_todos`, filesystem, shell (`execute`)
  - `summary-agent` subagent for file/YouTube summarize flows
  - `CompositeBackend` with workspace shell under project root
  - Structured output: `DeepAgentTurnSummary` (summary, key_outcomes, artifacts)
- **Cross-turn continuity** — shared `thread_id` with `MemorySaver` checkpointer; prior turn messages replayed from `deep_agent_last_output` before each new voice task (resets on quit)
- **HITL** — `HumanInTheLoopMiddleware` on shell, file writes/edits, `transcribe_audio`, and `ask_user`; CLI decisions via `utils/hitl.py`
- **LangSmith** — `configure_langsmith_tracing()` at startup; env vars in `.env.example`
- **Dependencies** — `deepagents`, `langsmith`, `langgraph-checkpoint`
- **Tests** — workflow loop (`tests/workflow/`), agent middleware/tools (`tests/agent/`), HITL and LangSmith utils (`tests/utils/`)

### Live microphone STT (earlier)

- `LiveWhisperProducer` / `LiveWhisperConsumer` / `LiveWhisperSession` under `src/voice_agent/models/live_whisper/`
- `sounddevice` capture → batched `faster-whisper` + VAD; Enter stops recording (background stdin listener)
- Defaults: `medium` model, CUDA, `int8_float16`
- Optional extras: `live` / `whisper_faster` → `faster-whisper`; `benchmark` for integration grids
- Live integration benchmark: `tests/models/live_whisper/test_live_transcription_benchmark.py`

Batch Whisper backends (`python`, `faster_whisper`, `openai_whisper_local`, `auto`) remain available to the deep agent via `transcribe_audio` and legacy helper nodes, not as the default graph entry.

## Project Layout

```text
voice_agent/
├── main.py
├── pyproject.toml
├── scripts/
│   └── run_default_youtube.sh   # uv run python main.py
├── data/
│   ├── temp/                    # normalized audio + transcripts
│   └── test/                    # benchmark output files
├── src/voice_agent/
│   ├── agent/
│   │   ├── deep_agent.py        # create_deep_agent + turn runner
│   │   ├── middleware.py        # HITL + retry policies
│   │   ├── summary_agent.py
│   │   ├── tools/               # ask_user, transcribe_audio
│   │   ├── subagents/           # summary-agent
│   │   └── prompts/
│   ├── models/
│   │   ├── whisper/             # batch file transcription
│   │   └── live_whisper/        # live mic producer/consumer/session
│   ├── workflow/                # LangGraph graph + nodes
│   ├── utils/                   # hitl, langsmith, transcription, audio, VRAM
│   └── schemas/
└── tests/
    ├── agent/
    ├── models/
    │   ├── whisper/
    │   └── live_whisper/
    ├── workflow/
    └── utils/
```

## Tech Stack

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- LangGraph + langgraph-checkpoint
- LangChain + langchain-community
- [deepagents](https://github.com/langchain-ai/deepagents) (`create_deep_agent`)
- LangSmith (tracing)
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

### Batch transcription backends (tools / legacy helpers)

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

- Speak your task when prompted; press **Enter** to stop each capture.
- Say **quit** or **q** in the voice transcript to end the session.
- Cross-turn context: same deep-agent `thread_id` and replayed prior messages until quit (in-memory checkpointer; not durable across process restarts).
- Sensitive tool calls (shell, file writes/edits, transcription, `ask_user`) pause for CLI approval via HITL middleware.

## Tests

Unit tests (Whisper service):

```bash
PYTHONPATH=src uv run python -m pytest tests/models/whisper/test_settings.py tests/models/whisper/test_normalizer.py tests/models/whisper/test_service.py
```

Workflow, agents, and utilities:

```bash
PYTHONPATH=src uv run python -m pytest tests/workflow/ tests/agent/ tests/utils/test_hitl.py tests/utils/test_langsmith_tracing.py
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

- [ ] Improve live producer strategy for more consistent live speech-to-text
- [ ] Add durable conversation history for the deep agent (beyond in-memory thread replay)
- [ ] Automatically detect when the user stops speaking (replace Enter-to-stop)
- [ ] Reduce the number of HITL CLI approval prompts
- [ ] Parse conversations into speaker-attributed output with speaker list
- [ ] Add package CLI command for the voice session and optional legacy source modes
- [ ] Add optional persistence for transcripts and summaries

## Development Notes

- Keep batch speech-to-text behind `models/whisper/` and live mic STT behind `models/live_whisper/`.
- Keep preprocessing and file transcription deterministic for repeatable tests.
- Live benchmark uses real model inference with paced chunk enqueue (mocks mic timing, not the model).
- Default graph is voice-only; batch transcribe/summarize paths live on deep-agent tools and backward-compatible node helpers.
