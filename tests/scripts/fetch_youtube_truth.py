#!/usr/bin/env python3
"""Fetch and store the ground-truth transcript fixture for benchmark tests."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata

VIDEO_ID = "xzcaW7c98_s"
VIDEO_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"
OUTPUT_PATH = (
    Path(__file__).resolve().parents[1] / "fixtures" / "transcripts" / f"{VIDEO_ID}.en.txt"
)
_TOKEN_PATTERN = re.compile(r"\w+(?:'\w+)?", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower().replace("_", " ")
    tokens = _TOKEN_PATTERN.findall(normalized)
    return " ".join(tokens)


def _join_and_normalize_lines(lines: Iterable[str]) -> str:
    merged = " ".join(part.strip() for part in lines if part and part.strip())
    return normalize_text(merged)


def _fetch_with_youtube_transcript_api(video_id: str) -> str | None:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return None

    api = YouTubeTranscriptApi()
    try:
        transcript = api.fetch(video_id, languages=["en"])
        text_lines = [snippet.text for snippet in transcript]
        if text_lines:
            return _join_and_normalize_lines(text_lines)
    except Exception:
        pass

    try:
        transcript_items = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
    except Exception:
        return None

    text_lines = [str(item.get("text", "")) for item in transcript_items]
    if not text_lines:
        return None
    return _join_and_normalize_lines(text_lines)


def _strip_vtt_payload(vtt_text: str) -> str:
    cleaned_lines: list[str] = []
    for raw_line in vtt_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("WEBVTT") or line.startswith("NOTE"):
            continue
        if "-->" in line:
            continue
        if line.isdigit():
            continue
        cleaned_lines.append(line)
    return _join_and_normalize_lines(cleaned_lines)


def _fetch_with_ytdlp(video_url: str) -> str | None:
    with tempfile.TemporaryDirectory(prefix="yt-truth-") as tmp_dir:
        temp_path = Path(tmp_dir)
        output_template = temp_path / "%(id)s.%(ext)s"
        command = [
            "yt-dlp",
            "--skip-download",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs",
            "en",
            "--sub-format",
            "vtt",
            "-o",
            str(output_template),
            video_url,
        ]
        try:
            completed = subprocess.run(command, check=False, capture_output=True, text=True)
        except FileNotFoundError:
            return None

        if completed.returncode != 0:
            return None

        candidates = sorted(temp_path.glob(f"{VIDEO_ID}*.vtt"))
        if not candidates:
            return None

        vtt_text = candidates[0].read_text(encoding="utf-8", errors="ignore")
        parsed = _strip_vtt_payload(vtt_text)
        return parsed or None


def main() -> int:
    transcript = _fetch_with_youtube_transcript_api(VIDEO_ID)
    if transcript is None:
        transcript = _fetch_with_ytdlp(VIDEO_URL)

    if not transcript:
        raise RuntimeError(
            "Unable to fetch transcript via youtube-transcript-api or yt-dlp captions."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(transcript + "\n", encoding="utf-8")
    print(f"Wrote normalized transcript to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
