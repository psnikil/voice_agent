from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voice_agent.models.whisper import WhisperTranscriptionService
from voice_agent.utils.youtube_processing import process_youtube_link

DEFAULT_YOUTUBE_LINK = "https://www.youtube.com/watch?v=xzcaW7c98_s&list=PLvIrGFTu4-9SIwV0Y2JxyD_uMIwNqjD-I"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run voice agent YouTube transcription pipeline.")
    parser.add_argument(
        "--youtube-link",
        default=DEFAULT_YOUTUBE_LINK,
        help="YouTube URL input for preprocessing and transcription.",
    )
    args = parser.parse_args()

    source_audio = process_youtube_link(args.youtube_link)
    transcription = WhisperTranscriptionService().transcribe(source_audio)

    print("Transcription completed")
    print(f"Backend: {transcription.backend.value}")
    print(f"Model: {transcription.model_name}")
    print(f"Text preview: {transcription.full_text[:280]}")


if __name__ == "__main__":
    main()
