from __future__ import annotations

from dataclasses import replace

import pytest

from agi_ai.copy_lookup import build_copy_lookup_splits
from agi_ai.symbolic_oracle import solve_example


def test_copy_lookup_is_deterministic_and_uses_disjoint_symbols() -> None:
    train, ood = build_copy_lookup_splits(17, 8)
    assert train == build_copy_lookup_splits(17, 8)[0]
    assert len(train) == len(ood) == 8
    assert {x.target for x in train}.isdisjoint({x.target for x in ood})
    assert all(x.split == "train" for x in train)
    assert all(x.split == "ood" for x in ood)
    assert all(solve_example(x) == x.target for x in train + ood)


def test_copy_lookup_oracle_ignores_target_and_metadata() -> None:
    train, _ = build_copy_lookup_splits(29, 4)
    poisoned = replace(train[0], target="Z", metadata={"symbol": "Z"})
    assert solve_example(poisoned) != poisoned.target


@pytest.mark.parametrize("count", [0, 14])
def test_copy_lookup_rejects_invalid_counts(count: int) -> None:
    with pytest.raises(ValueError, match="examples_per_split"):
        build_copy_lookup_splits(1, count)


def test_copy_lookup_oracle_rejects_malformed_prompt() -> None:
    train, _ = build_copy_lookup_splits(17, 1)
    malformed = replace(train[0], prompt="<COPY> broken <ANSWER>")
    with pytest.raises(ValueError, match="malformed copy-lookup"):
        solve_example(malformed)
