from __future__ import annotations

from dataclasses import replace

import pytest

from agi_ai.associative_retrieval import (
    build_associative_retrieval_examples,
    build_associative_retrieval_splits,
)
from agi_ai.symbolic_oracle import solve_example


def test_associative_retrieval_oracle_solves_prompt_only() -> None:
    train, evaluations = build_associative_retrieval_splits(17, 24, 8)
    assert len(train) == 24
    assert {len(items) for items in evaluations.values()} == {8}
    for example in train + [item for items in evaluations.values() for item in items]:
        assert solve_example(example) == example.target


def test_associative_retrieval_holds_out_context_lengths() -> None:
    train, evaluations = build_associative_retrieval_splits(29, 24, 8)
    assert {int(item.metadata["fact_count"]) for item in train} == {2, 4, 8}
    assert set(evaluations) == {16, 24}
    assert all(
        int(item.metadata["fact_count"]) == length
        for length, items in evaluations.items()
        for item in items
    )


def test_associative_oracle_ignores_target_and_metadata() -> None:
    examples = build_associative_retrieval_examples(31, 4, (4,), "train")
    poisoned = replace(examples[0], target="V31", metadata={"query_key": "K31"})
    assert solve_example(poisoned) != poisoned.target


def test_associative_oracle_rejects_missing_query_key() -> None:
    examples = build_associative_retrieval_examples(37, 2, (2,), "train")
    query_key = examples[0].metadata["query_key"]
    prompt = examples[0].prompt.replace(
        f"<QUERY> {query_key} <ANSWER>", "<QUERY> K99 <ANSWER>"
    )
    malformed = replace(examples[0], prompt=prompt)
    with pytest.raises(ValueError, match="absent"):
        solve_example(malformed)
