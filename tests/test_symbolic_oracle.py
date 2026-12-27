from __future__ import annotations

from dataclasses import replace

import pytest

from agi_ai.benchmark import build_suite
from agi_ai.symbolic_oracle import solve_example


@pytest.mark.parametrize("seed", [17, 29, 43, 71, 101])
def test_symbolic_oracle_solves_every_task_on_train_and_ood(seed: int) -> None:
    train, ood = build_suite(seed=seed, examples_per_task=32)
    for example in train + ood:
        assert solve_example(example) == example.target


def test_oracle_uses_prompt_not_target_or_metadata() -> None:
    train, _ = build_suite(seed=17, examples_per_task=2)
    example = next(item for item in train if item.task == "delayed_retrieval")
    poisoned = replace(example, target="WRONG", metadata={"key": "NOT_THE_KEY"})
    assert solve_example(poisoned) != poisoned.target


def test_oracle_rejects_malformed_prompt() -> None:
    train, _ = build_suite(seed=17, examples_per_task=1)
    example = next(item for item in train if item.task == "delayed_retrieval")
    malformed = replace(example, prompt="<FACTS> broken <QUERY> missing")
    with pytest.raises(ValueError, match="malformed"):
        solve_example(malformed)
