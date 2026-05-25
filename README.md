# Voice Agent

## Overview

Voice Agent preprocesses `--source local_file` inputs (YouTube URL or local media path) or `--source live_voice` microphone audio, transcribes with a backend-agnostic Whisper stack or a live `faster-whisper` pipeline, and (for file input) produces a structured summary through a LangGraph workflow.

### Workflow routing

```text
START -> router
           |-- live_voice  -> live mic STT -> END (prints transcript)
           |-- local_file  -> transcribe_file -> summarize -> END
```

Current implemented flow:

- `local_file`: YouTube URL or local file → normalize → batch Whisper transcription → persist transcript → Ollama summary
- `live_voice`: microphone → asyncio producer/consumer queue → batched CUDA `faster-whisper` → print final transcript and exit (no summarize step)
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
WHISPER_MODEL=base
WHISPER_DEVICE=cuda
WHISPER_LANGUAGE=
WHISPER_LC_DEVICE=cuda
WHISPER_LC_MODEL=openai/whisper-base
FASTER_WHISPER_MODEL_SIZE=base
WHISPER_SOURCE_MODE=local_file

LIVE_WHISPER_MODEL=base
LIVE_WHISPER_DEVICE=cuda
LIVE_WHISPER_COMPUTE_TYPE=int8_float16
LIVE_WHISPER_SAMPLE_RATE=16000
LIVE_WHISPER_CHUNK_SECONDS=1.0
LIVE_WHISPER_QUEUE_MAXSIZE=32
LIVE_WHISPER_CONSUMER_BATCH_SIZE=8
LIVE_WHISPER_CONSUMER_WAIT_SECONDS=0.2
LIVE_WHISPER_STOP_POLL_SECONDS=0.1
LIVE_WHISPER_STOP_KEY=q

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:14b
OLLAMA_TEMPERATURE=0.2
```

### Batch transcription backends (`local_file`)

The file transcription service accepts `SourceAudio` and returns `TranscriptionResult`.

| Backend | Notes |
|--------|--------|
| `python` | Default; `openai-whisper` |
| `faster_whisper` | LangChain `FasterWhisperParser` |
| `openai_whisper_local` | Local transformers path |
| `auto` | Prefer `faster_whisper` when importable |

## Running the Project

### `local_file` (default)

YouTube URL:

```bash
uv run python main.py --source local_file --input "https://www.youtube.com/watch?v=xzcaW7c98_s"
```

Local media file:

```bash
uv run python main.py --source local_file --input "/absolute/path/to/media.mp4"
```

Omit `--input` to use the built-in default YouTube URL in `main.py`.

### `live_voice`

Microphone streaming (graph ends after transcript; no summary):

```bash
uv run python main.py --source live_voice
```

Or use the helper script:

```bash
./scripts/run_default_youtube.sh
```

Stop capture: type `LIVE_WHISPER_STOP_KEY` (default `q`) and press Enter. Final transcript is printed to the terminal.

Optional stop key override:

```bash
uv run python main.py --source live_voice --stop-key q
```

## Tests

Unit tests (Whisper service):

```bash
PYTHONPATH=src uv run python -m pytest tests/models/whisper/test_settings.py tests/models/whisper/test_normalizer.py tests/models/whisper/test_service.py
```

Workflow and summary agent:

```bash
PYTHONPATH=src uv run python -m pytest tests/workflow/test_graph.py tests/workflow/test_nodes.py tests/agent/test_summary_agent.py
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

Live benchmark reports latency vs audio duration (RTF), WER/CER/token-F1, and average per-chunk end-to-end latency. A parametrized grid test for chunk-size tuning exists but is skipped by default.

## Roadmap

- [x] Add summarization agent implementation and structured summary outputs
- [ ] Parse conversations into speaker-attributed output with speaker list
- [x] Add live speech-to-text input from user microphone
- [ ] Add package CLI command for `run --source ...`
- [ ] Add optional persistence for transcripts and summaries

## Development Notes

- Keep batch speech-to-text behind `models/whisper/` and live mic STT behind `models/live_whisper/`.
- Keep preprocessing and file transcription deterministic for repeatable tests.
- Live benchmark uses real model inference with paced chunk enqueue (mocks mic timing, not the model).
- Keep summarization decoupled from ingestion; only the `local_file` branch runs `summarize`.
