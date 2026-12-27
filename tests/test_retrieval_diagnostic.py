from __future__ import annotations

from scripts.run_retrieval_diagnostic import (
    FACT_COUNTS,
    POSITIONS,
    VALUE_LENGTHS,
    build_retrieval_examples,
)


def test_factor_grid_is_complete_and_balanced() -> None:
    train = build_retrieval_examples(17, "train", 2)
    ood = build_retrieval_examples(17, "ood", 2)
    assert len(train) == len(ood) == 54
    assert len({(x.metadata["fact_count"], x.metadata["target_position"], x.metadata["value_length"]) for x in train}) == 27

def test_train_and_ood_target_value_ranges_are_disjoint() -> None:
    train = build_retrieval_examples(17, "train", 8)
    ood = build_retrieval_examples(17, "ood", 8)
    assert {x.target for x in train}.isdisjoint({x.target for x in ood})

def test_target_fact_is_at_declared_position_and_prompt_fits_128_bytes() -> None:
    for split in ("train", "ood"):
        for row in build_retrieval_examples(29, split, 4):
            facts = row.prompt.split("F:", 1)[1].split(";Q=", 1)[0].split(";")
            index = int(row.metadata["target_index"])
            assert facts[index].split("=", 1)[0] == row.metadata["target_key"]
            assert f";Q={row.metadata['target_key']} " in row.prompt
            assert row.target.startswith(f"P{index:X}V")
            assert len(row.prompt.encode("utf-8")) <= 128

def test_factor_levels_are_explicit() -> None:
    assert FACT_COUNTS == (4, 8, 12)
    assert POSITIONS == ("front", "middle", "end")
    assert VALUE_LENGTHS == (2, 4, 6)

def test_value_copy_parser_is_independent_of_position_parser() -> None:
    from scripts.run_retrieval_diagnostic import parse_prediction

    assert parse_prediction("PXV0012") == (None, "0012")
    assert parse_prediction("PAV") == ("A", None)

def test_query_key_does_not_encode_fact_position() -> None:
    rows = build_retrieval_examples(101, "train", 4)
    assert any(row.metadata["target_key"] != f"{int(row.metadata['target_index']):X}" for row in rows)
