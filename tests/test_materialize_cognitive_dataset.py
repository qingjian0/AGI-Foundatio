"""Tests for deterministic UAGI-025 dataset materialization."""
from __future__ import annotations

import json

import pytest

from agi_ai.benchmark import TaskExample, build_partitioned_suite
from scripts.materialize_cognitive_dataset import materialize_dataset


def _examples() -> list[TaskExample]:
    return [
        TaskExample("retrieval", "train", "<FACTS> key=A <QUERY> key <ANSWER>", "A", {"k": "1"}),
        TaskExample("retrieval", "ood", "<FACTS> key=B <QUERY> key <ANSWER>", "B", {"k": "2"}),
    ]


def test_materialization_is_deterministic_and_hashes_files(tmp_path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    a = materialize_dataset(_examples(), first, seed=17)
    b = materialize_dataset(_examples(), second, seed=17)

    assert a == b
    assert (first / "train.jsonl").read_bytes() == (second / "train.jsonl").read_bytes()
    assert a["split_counts"] == {"dev": 0, "ood": 1, "test": 0, "train": 1}
    for details in a["splits"].values():
        import hashlib

        payload = (first / details["file"]).read_bytes()
        assert details["sha256"] == hashlib.sha256(payload).hexdigest()
        records = [json.loads(line) for line in payload.splitlines()]
        assert all(record["prompt"].endswith("<ANSWER>") for record in records)


def test_example_ids_are_stable_and_split_metadata_is_not_prompt(tmp_path) -> None:
    manifest = materialize_dataset(_examples(), tmp_path, seed=3)
    train = json.loads((tmp_path / "train.jsonl").read_text(encoding="utf-8"))
    assert len(train["example_id"]) == 24
    assert "train" not in train["prompt"]
    assert train["split"] == "train"
    assert manifest["generator_version"]


@pytest.mark.parametrize(
    "examples",
    [
        [
            TaskExample("task", "train", "<Q> x <ANSWER>", "x", {}),
            TaskExample("task", "ood", "<Q> x <ANSWER>", "y", {}),
        ],
        [
            TaskExample("task", "train", "<Q>  x <ANSWER>", "x", {}),
            TaskExample("task", "ood", "<Q> x <ANSWER>", "y", {}),
        ],
    ],
)
def test_exact_and_normalized_duplicates_are_rejected(tmp_path, examples) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        materialize_dataset(examples, tmp_path, seed=0)


def test_materialize_partitioned_suite_writes_all_splits_without_leakage(tmp_path) -> None:
    partitions = build_partitioned_suite(seed=42, examples_per_task=3)
    examples = [item for split_items in partitions.values() for item in split_items]
    manifest = materialize_dataset(examples, tmp_path, seed=42)

    assert manifest["split_counts"] == {
        "dev": 15,
        "ood": 15,
        "test": 15,
        "train": 15,
    }
    for split in ("train", "dev", "test", "ood"):
        rows = [
            json.loads(line)
            for line in (tmp_path / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 15
        assert all(row["split"] == split for row in rows)
        assert all(row["split"] not in row["prompt"] for row in rows)


def test_incomplete_or_invalid_split_metadata_is_rejected(tmp_path) -> None:
    bad = [TaskExample("task", "validation", "<Q> x <ANSWER>", "x", {})]
    with pytest.raises(ValueError, match="unsupported split"):
        materialize_dataset(bad, tmp_path, seed=0)
