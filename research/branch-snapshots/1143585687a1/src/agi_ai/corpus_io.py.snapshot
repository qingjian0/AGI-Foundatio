"""Shared readers for filtered corpus JSONL and plain-text inputs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path


def iter_text_documents(
    paths: list[Path], input_format: str = "jsonl", *, preserve_raw: bool = False
) -> Iterator[tuple[str, dict[str, object]]]:
    """Yield document text and minimal provenance without serializing JSON metadata as text."""
    if input_format not in {"jsonl", "text"}:
        raise ValueError("input_format must be 'jsonl' or 'text'")

    if preserve_raw and input_format != "jsonl":
        raise ValueError("Raw document preservation requires JSONL input")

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
                    source = source if isinstance(source, dict) else {}
                    source_id = source.get("source_id")
                    content_sha256 = record.get("content_sha256")
                    if not isinstance(content_sha256, str) or not content_sha256:
                        payload = text if preserve_raw else text.strip()
                        content_sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()
                    metadata = {
                        "record_id": record.get("id", record.get(
                            "document_id", f"{path.name}:{line_number}"
                        )),
                        "split": record.get("split"),
                        "source_id": source_id,
                        "content_sha256": content_sha256,
                        "document_url": record.get("document_url"),
                        "primary_category": record.get("primary_category") or source.get("category"),
                        "config": source.get("config") or "default-config",
                        "dataset_revision": source.get("dataset_revision"),
                        "source_url": source.get("source_url"),
                        "declared_license": source.get("declared_license", source.get("license")),
                        "license_review_status": source.get("license_review_status"),
                    }
                if not preserve_raw:
                    text = text.strip()
                if text:
                    yield text, metadata


def iter_tokenizer_chunks(text: str, chunk_bytes: int = 32768) -> Iterator[str]:
    """Split documents into UTF-8 byte-bounded, whitespace-aware tokenizer chunks."""
    if chunk_bytes < 4:
        raise ValueError("chunk_bytes must be at least 4 to fit one Unicode code point")
    remaining = " ".join(text.split())
    while remaining:
        if len(remaining.encode("utf-8")) <= chunk_bytes:
            yield remaining
            break
        used_bytes = 0
        end = 0
        for index, character in enumerate(remaining):
            character_bytes = len(character.encode("utf-8"))
            if used_bytes + character_bytes > chunk_bytes:
                break
            used_bytes += character_bytes
            end = index + 1
        boundary = remaining.rfind(" ", 0, end)
        if boundary <= 0:
            boundary = end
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
