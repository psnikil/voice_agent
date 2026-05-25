#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DEFAULT_YOUTUBE_LINK="https://www.youtube.com/watch?v=xzcaW7c98_s&list=PLvIrGFTu4-9SIwV0Y2JxyD_uMIwNqjD-I"

uv run python main.py --input "$DEFAULT_YOUTUBE_LINK"
