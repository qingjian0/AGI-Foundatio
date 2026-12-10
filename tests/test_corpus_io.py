import json
from pathlib import Path

import pytest

from agi_ai.corpus_io import iter_text_documents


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
        {"record_id": "doc-001", "split": "train", "source_id": "wiki-en"},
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
