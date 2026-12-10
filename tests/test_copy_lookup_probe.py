from __future__ import annotations

import pytest

from agi_ai.benchmark import build_copy_suite


def test_copy_suite_is_deterministic_and_has_disjoint_payloads() -> None:
    train, ood = build_copy_suite(seed=17, examples_per_split=16)
    assert train == build_copy_suite(seed=17, examples_per_split=16)[0]
    assert len(train) == len(ood) == 16
    assert {item.target for item in train}.isdisjoint({item.target for item in ood})
    assert all(item.prompt.endswith("<ANSWER>") for item in train + ood)
    assert all(item.prompt.split()[1] == item.target for item in train + ood)


def test_copy_suite_rejects_empty_split() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        build_copy_suite(seed=1, examples_per_split=0)
