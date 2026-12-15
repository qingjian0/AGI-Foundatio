from __future__ import annotations

import json
from pathlib import Path

from agi_ai.corpus_io import iter_text_documents


def test_corpus_reader_falls_back_to_source_category_and_default_config(tmp_path: Path) -> None:
    source = {
        "source_id": "fixture/source",
        "category": "zh-general",
        "config": None,
    }
    record = {"text": "A sufficiently long fixture text.", "source": source, "split": "train"}
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    _, metadata = next(iter_text_documents([path]))

    assert metadata["primary_category"] == "zh-general"
    assert metadata["config"] == "default-config"
