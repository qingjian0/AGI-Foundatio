"""Shared readers for filtered corpus JSONL and plain-text inputs."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path


def iter_text_documents(
    paths: list[Path], input_format: str = "jsonl"
) -> Iterator[tuple[str, dict[str, object]]]:
    """Yield document text and minimal provenance without serializing JSON metadata as text."""
    if input_format not in {"jsonl", "text"}:
        raise ValueError("input_format must be 'jsonl' or 'text'")

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8", errors="strict") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                if input_format == "text":
                    text = line.strip()
                    metadata: dict[str, object] = {
                        "record_id": f"{path.name}:{line_number}",
                        "split": None,
                        "source_id": None,
                    }
                else:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"invalid JSONL record at {path}:{line_number}"
                        ) from exc
                    if not isinstance(record, dict):
                        raise ValueError(f"JSONL record must be an object at {path}:{line_number}")
                    text = record.get("text")
                    if not isinstance(text, str):
                        raise ValueError(
                            f"JSONL record requires a string 'text' field at {path}:{line_number}"
                        )
                    source = record.get("source")
                    source_id = source.get("source_id") if isinstance(source, dict) else None
                    metadata = {
                        "record_id": record.get("id", f"{path.name}:{line_number}"),
                        "split": record.get("split"),
                        "source_id": source_id,
                    }
                text = text.strip()
                if text:
                    yield text, metadata


def iter_tokenizer_chunks(text: str, chunk_chars: int = 32768) -> Iterator[str]:
    """Split long documents into bounded, whitespace-aware tokenizer training chunks."""
    if chunk_chars < 1:
        raise ValueError("chunk_chars must be positive")
    remaining = " ".join(text.split())
    while remaining:
        if len(remaining) <= chunk_chars:
            yield remaining
            break
        boundary = remaining.rfind(" ", 0, chunk_chars + 1)
        if boundary <= 0:
            boundary = chunk_chars
        chunk = remaining[:boundary].strip()
        if chunk:
            yield chunk
        remaining = remaining[boundary:].strip()


def validate_tokenizer_training_splits(
    split_values: set[str | None], require_train_label: bool = False
) -> None:
    """Prevent tokenizer fitting on held-out or mixed split inputs."""
    if len(split_values) > 1:
        raise ValueError("tokenizer input must contain exactly one split")
    split = next(iter(split_values), None)
    if require_train_label and split is None:
        raise ValueError("JSONL tokenizer input must carry an explicit train split")
    if split is not None and split != "train":
        raise ValueError("tokenizer may only be trained on the train split")
