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
    alphabet = set("ABCDWXYZ")
    assert set("".join(item.target for item in train)) <= alphabet
    assert set("".join(item.target for item in ood)) <= alphabet


def test_copy_suite_rejects_invalid_split_size() -> None:
    with pytest.raises(ValueError, match=r"\[1, 288\]"):
        build_copy_suite(seed=1, examples_per_split=0)
    with pytest.raises(ValueError, match=r"\[1, 288\]"):
        build_copy_suite(seed=1, examples_per_split=289)


def test_multi_example_copy_splits_cover_shared_alphabet() -> None:
    train, ood = build_copy_suite(seed=17, examples_per_split=4)
    alphabet = set("ABCDWXYZ")
    assert set("".join(item.target for item in train)) == alphabet
    assert set("".join(item.target for item in ood)) == alphabet
    assert {item.target for item in train}.isdisjoint({item.target for item in ood})
    assert all(2 <= len(item.target) <= 3 for item in train + ood)


def test_symbol_copy_suite_covers_symbols_and_teaches_variable_length_outputs() -> None:
    from agi_ai.benchmark import build_symbol_copy_suite

    train, ood = build_symbol_copy_suite(seed=29, ood_examples=24)
    alphabet = set("ABCDWXYZ")
    assert len(train) == 72
    assert len(ood) == 24
    assert {item.target for item in train if len(item.target) == 1} == alphabet
    assert {item.metadata["regime"] for item in train} == {"single_symbol", "multi_symbol"}
    assert {item.metadata["length"] for item in train} >= {"1", "2", "3", "4"}
    assert all(2 <= len(item.target) <= 4 for item in ood)
    assert set("".join(item.target for item in ood)) <= alphabet
    assert {item.target for item in train}.isdisjoint({item.target for item in ood})
    assert all(item.metadata["regime"] == "heldout_composition" for item in ood)


def test_symbol_copy_suite_is_deterministic_and_validates_count() -> None:
    from agi_ai.benchmark import build_symbol_copy_suite

    assert build_symbol_copy_suite(17, 12) == build_symbol_copy_suite(17, 12)
    with pytest.raises(ValueError, match=r"\\[1, 288\\]"):
        build_symbol_copy_suite(17, 0)
