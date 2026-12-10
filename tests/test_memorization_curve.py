from __future__ import annotations

import pytest

from agi_ai.benchmark import build_suite
from scripts.train_task_model import limit_examples_per_task


def test_limit_examples_per_task_keeps_nested_deterministic_prefixes() -> None:
    train, _ = build_suite(seed=17, examples_per_task=8)
    small = limit_examples_per_task(train, 2)
    large = limit_examples_per_task(train, 4)
    assert len(small) == 10
    assert len(large) == 20
    assert small == limit_examples_per_task(large, 2)
    assert {item.task for item in small} == {
        "delayed_retrieval",
        "compositional_rules",
        "causal_intervention",
        "grid_planning",
        "selective_unknown",
    }


def test_limit_examples_per_task_rejects_non_positive_limit() -> None:
    train, _ = build_suite(seed=17, examples_per_task=1)
    with pytest.raises(ValueError, match="must be positive"):
        limit_examples_per_task(train, 0)
