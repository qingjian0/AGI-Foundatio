from __future__ import annotations

import pytest

from agi_ai.retrieval_curriculum import build_retrieval_curriculum
from agi_ai.symbolic_oracle import solve_example


@pytest.mark.parametrize("stage,expected_facts", [(0, 1), (1, 3), (2, 9), (3, 9)])
def test_curriculum_examples_are_oracle_solvable(stage: int, expected_facts: int) -> None:
    train = build_retrieval_curriculum(17, 8, "train", stage)
    ood = build_retrieval_curriculum(17, 8, "ood", stage)
    assert len(train) == len(ood) == 8
    assert all(len(item.prompt.split("<FACTS> ", 1)[1].split(" <QUERY>", 1)[0].split(" ; ")) == expected_facts
               for item in train + ood)
    assert all(solve_example(item) == item.target for item in train + ood)


def test_curriculum_is_deterministic_and_ood_keys_are_disjoint() -> None:
    first = build_retrieval_curriculum(29, 4, "train", 3)
    second = build_retrieval_curriculum(29, 4, "train", 3)
    ood = build_retrieval_curriculum(29, 4, "ood", 3)
    assert first == second
    assert {item.metadata["curriculum_stage"] for item in first} == {"3"}
    assert all(item.prompt != other.prompt for item in first for other in ood)


def test_curriculum_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="count"):
        build_retrieval_curriculum(1, 0, "train", 0)
    with pytest.raises(ValueError, match="split"):
        build_retrieval_curriculum(1, 1, "validation", 0)
    with pytest.raises(ValueError, match="stage"):
        build_retrieval_curriculum(1, 1, "train", 4)
