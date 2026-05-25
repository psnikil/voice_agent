"""Benchmark metric helpers for Whisper integration tests."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import re
import unicodedata


_TOKEN_PATTERN = re.compile(r"\w+(?:'\w+)?", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize text into lowercase space-delimited tokens."""
    normalized = unicodedata.normalize("NFKC", text).lower().replace("_", " ")
    tokens = _TOKEN_PATTERN.findall(normalized)
    return " ".join(tokens)


def _levenshtein_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)

    previous_row = list(range(len(hypothesis) + 1))
    for ref_index, ref_item in enumerate(reference, start=1):
        current_row = [ref_index]
        for hyp_index, hyp_item in enumerate(hypothesis, start=1):
            insertions = current_row[hyp_index - 1] + 1
            deletions = previous_row[hyp_index] + 1
            substitutions = previous_row[hyp_index - 1] + (ref_item != hyp_item)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def _error_rate(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    distance = _levenshtein_distance(reference, hypothesis)
    return distance / len(reference)


def word_error_rate(reference_text: str, hypothesis_text: str) -> float:
    """Compute WER after shared normalization."""
    reference_tokens = normalize_text(reference_text).split()
    hypothesis_tokens = normalize_text(hypothesis_text).split()
    return _error_rate(reference_tokens, hypothesis_tokens)


def char_error_rate(reference_text: str, hypothesis_text: str) -> float:
    """Compute CER after shared normalization."""
    reference_chars = list(normalize_text(reference_text).replace(" ", ""))
    hypothesis_chars = list(normalize_text(hypothesis_text).replace(" ", ""))
    return _error_rate(reference_chars, hypothesis_chars)


def token_f1(reference_text: str, hypothesis_text: str) -> float:
    """Compute token-level F1 using multiset overlap."""
    reference_tokens = normalize_text(reference_text).split()
    hypothesis_tokens = normalize_text(hypothesis_text).split()
    if not reference_tokens and not hypothesis_tokens:
        return 1.0
    if not reference_tokens or not hypothesis_tokens:
        return 0.0

    reference_counter = Counter(reference_tokens)
    hypothesis_counter = Counter(hypothesis_tokens)
    overlap = sum((reference_counter & hypothesis_counter).values())
    precision = overlap / len(hypothesis_tokens)
    recall = overlap / len(reference_tokens)
    if precision == 0.0 and recall == 0.0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def format_metrics_table(rows: Sequence[Mapping[str, object]]) -> str:
    """Render benchmark rows as a compact plain-text table."""
    if not rows:
        return "No benchmark results collected."

    headers = ("backend", "latency", "WER", "CER", "token_F1")
    table_rows = []
    for row in rows:
        backend = str(row.get("backend", "unknown"))
        latency = float(row.get("latency_seconds", 0.0))
        wer = float(row.get("wer", 0.0))
        cer = float(row.get("cer", 0.0))
        f1 = float(row.get("token_f1", 0.0))
        table_rows.append(
            (
                backend,
                f"{latency:.3f}s",
                f"{wer:.2%}",
                f"{cer:.2%}",
                f"{f1:.2%}",
            )
        )

    widths = [len(header) for header in headers]
    for row in table_rows:
        widths = [max(width, len(value)) for width, value in zip(widths, row, strict=True)]

    def _format(values: Sequence[str]) -> str:
        return " | ".join(value.ljust(width) for value, width in zip(values, widths, strict=True))

    separator = "-+-".join("-" * width for width in widths)
    lines = [_format(headers), separator]
    lines.extend(_format(row) for row in table_rows)
    return "\n".join(lines)
