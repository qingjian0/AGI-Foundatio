from __future__ import annotations

from dataclasses import replace

import pytest

from agi_ai.copy_lookup import build_copy_lookup_splits
from agi_ai.symbolic_oracle import solve_example


def test_copy_lookup_holds_out_combinations_not_unseen_bytes() -> None:
    train, ood = build_copy_lookup_splits(17, 8)
    assert train == build_copy_lookup_splits(17, 8)[0]
    assert len(train) == len(ood) == 8
    assert {x.target for x in train} == {x.target for x in ood}
    assert {x.prompt for x in train}.isdisjoint({x.prompt for x in ood})
    assert {x.prompt[0] for x in train} == {"P", "Q"}
    assert {x.prompt[0] for x in ood} == {"P", "Q"}
    assert {x.prompt[1] for x in train + ood} == set("ABCDEFGH")
    assert all(len(x.prompt.encode("utf-8")) == 3 for x in train + ood)
    assert all(solve_example(x) == x.target for x in train + ood)


def test_copy_lookup_oracle_ignores_target_and_metadata() -> None:
    train, _ = build_copy_lookup_splits(29, 4)
    poisoned = replace(train[0], target="Z", metadata={"symbol": "Z", "prefix": "Q"})
    assert solve_example(poisoned) != poisoned.target


@pytest.mark.parametrize("count", [0, 1, 9])
def test_copy_lookup_rejects_invalid_counts(count: int) -> None:
    with pytest.raises(ValueError, match="even number"):
        build_copy_lookup_splits(1, count)


def test_copy_lookup_oracle_rejects_malformed_prompt() -> None:
    train, _ = build_copy_lookup_splits(17, 2)
    malformed = replace(train[0], prompt="AB|")
    with pytest.raises(ValueError, match="malformed copy-lookup"):
        solve_example(malformed)
