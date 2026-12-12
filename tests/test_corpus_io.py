import hashlib
import json
from pathlib import Path

import pytest

from agi_ai.corpus_io import (
    iter_text_documents,
    iter_tokenizer_chunks,
    validate_tokenizer_training_splits,
)


def test_jsonl_reader_extracts_text_and_provenance_only(tmp_path: Path) -> None:
    source = tmp_path / "train.jsonl"
    source.write_text(
        json.dumps({
            "id": "doc-001",
            "text": "  Actual document body.  ",
            "split": "train",
            "quality": {"score": 98},
            "source": {"source_id": "wiki-en"},
        }) + "\n",
        encoding="utf-8",
    )

    documents = list(iter_text_documents([source], "jsonl"))

    assert documents == [(
        "Actual document body.",
        {
            "record_id": "doc-001",
            "split": "train",
            "source_id": "wiki-en",
            "content_sha256": hashlib.sha256(
                "  Actual document body.  ".encode("utf-8")
            ).hexdigest(),
            "document_url": None,
            "primary_category": None,
            "config": None,
            "dataset_revision": None,
            "source_url": None,
            "declared_license": None,
            "license_review_status": None,
        },
    )]
    assert "quality" not in documents[0][0]
    assert "wiki-en" not in documents[0][0]


def test_jsonl_reader_rejects_missing_text(tmp_path: Path) -> None:
    source = tmp_path / "bad.jsonl"
    source.write_text(json.dumps({"id": "doc-002", "metadata": "not text"}) + "\n",
                      encoding="utf-8")

    with pytest.raises(ValueError, match="string 'text' field"):
        list(iter_text_documents([source], "jsonl"))


def test_plain_text_reader_remains_supported(tmp_path: Path) -> None:
    source = tmp_path / "plain.txt"
    source.write_text("first document\n\nsecond document\n", encoding="utf-8")

    documents = list(iter_text_documents([source], "text"))

    assert [item[0] for item in documents] == ["first document", "second document"]
    assert documents[0][1]["record_id"] == "plain.txt:1"


def test_jsonl_reader_rejects_invalid_json(tmp_path: Path) -> None:
    source = tmp_path / "invalid.jsonl"
    source.write_text("{not-json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSONL"):
        list(iter_text_documents([source], "jsonl"))


def test_tokenizer_accepts_train_only() -> None:
    validate_tokenizer_training_splits({"train"})


def test_tokenizer_accepts_unlabeled_plain_text() -> None:
    validate_tokenizer_training_splits({None})


def test_tokenizer_requires_explicit_train_label_for_jsonl() -> None:
    with pytest.raises(ValueError, match="explicit train split"):
        validate_tokenizer_training_splits({None}, require_train_label=True)


def test_tokenizer_rejects_validation_or_test_data() -> None:
    with pytest.raises(ValueError, match="train split"):
        validate_tokenizer_training_splits({"validation"})


def test_tokenizer_rejects_mixed_splits() -> None:
    with pytest.raises(ValueError, match="exactly one split"):
        validate_tokenizer_training_splits({"train", "validation"})


def test_tokenizer_chunks_preserve_long_document_content() -> None:
    document = ("alpha beta gamma " * 12000).strip()
    chunks = list(iter_tokenizer_chunks(document, chunk_bytes=4096))

    assert len(chunks) > 1
    assert all(0 < len(chunk.encode("utf-8")) <= 4096 for chunk in chunks)
    assert " ".join(chunks) == document


def test_tokenizer_chunks_respect_utf8_byte_limit() -> None:
    document = "𠮷" * 12000
    chunks = list(iter_tokenizer_chunks(document, chunk_bytes=4096))

    assert len(chunks) == 12
    assert all(len(chunk.encode("utf-8")) <= 4096 for chunk in chunks)
    assert "".join(chunks) == document


def test_tokenizer_chunker_rejects_too_small_limit() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        list(iter_tokenizer_chunks("text", chunk_bytes=3))
