from __future__ import annotations
import pytest
import torch
from scripts.run_retrieval_ablation import (
    RetrievalHeads, add_unknown_examples, decode_pointer_copy, target_copy_positions,
)
from scripts.run_retrieval_diagnostic import build_retrieval_examples


def test_target_copy_positions_uses_utf8_byte_offsets():
    prompt = "F:A=12;B=34;Q=B <A>"
    start = prompt.encode().index(b"34")
    assert target_copy_positions(prompt, "34") == [start, start + 1]


def test_pointer_decoder_copies_the_exact_source_span():
    prompt = "F:A=12;B=34;Q=B <A>"
    start = prompt.encode().index(b"34")
    assert decode_pointer_copy(prompt, start, 2) == "34"


def test_pointer_decoder_rejects_out_of_bounds_spans():
    with pytest.raises(ValueError):
        decode_pointer_copy("abc", 2, 2)
    with pytest.raises(ValueError):
        decode_pointer_copy("abc", -1, 1)


def test_pointer_decoder_copies_the_exact_source_span():
    prompt = "F:A=12;B=34;Q=B <A>"
    start = prompt.encode().index(b"34")
    assert decode_pointer_copy(prompt, start, 2) == "34"


def test_pointer_decoder_rejects_out_of_bounds_spans():
    with pytest.raises(ValueError):
        decode_pointer_copy("abc", 2, 2)
    with pytest.raises(ValueError):
        decode_pointer_copy("abc", -1, 1)


def test_target_copy_positions_rejects_missing_and_ambiguous_values():
    with pytest.raises(ValueError):
        target_copy_positions("F:A=12;Q=A <A>", "99")
    with pytest.raises(ValueError):
        target_copy_positions("F:A=12;B=12;Q=A <A>", "12")


def test_heads_emit_locator_pointer_length_and_route_logits():
    heads = RetrievalHeads(16)
    hidden = torch.randn(1, 30, 16)
    position, pointer, length, route = heads(hidden, 25)
    assert position.shape == (1, 12)
    assert pointer.shape == (1, 25)
    assert length.shape == (1, 6)
    assert route.shape == (1, 2)
    assert all(torch.isfinite(x).all() for x in (position, pointer, length, route))


def test_source_span_labels_cover_exact_value_bytes():
    rows = build_retrieval_examples(17, "train", 1)
    assert len(rows) == 27
    for row in rows:
        positions = target_copy_positions(row.prompt, row.metadata["target_value"])
        assert len(positions) == int(row.metadata["value_length"])
        assert row.prompt.encode()[positions[0]:positions[-1] + 1].decode() == row.metadata["target_value"]


def test_unknown_key_examples_are_added_for_every_condition():
    rows = build_retrieval_examples(29, "train", 2)
    expanded = add_unknown_examples(rows, seed=29)
    unknown = [row for row in expanded if row.metadata.get("answerable") == "false"]
    assert len(unknown) == len(rows)
    assert all(row.target == "UNKNOWN" for row in unknown)
    assert len({row.metadata["absent_query_key"] for row in unknown}) > 1
    assert all(row.metadata["absent_query_key"] in row.prompt for row in unknown)
    for row in unknown:
        facts = row.prompt.split(";Q=", 1)[0].split("F:", 1)[1].split(";")
        assert all(fact.split("=", 1)[0] != row.metadata["absent_query_key"] for fact in facts)
        assert row.metadata["absent_query_key"] in "0123456789ABCDEF"


def test_answerable_assignment_namespaces_remain_disjoint():
    train = build_retrieval_examples(43, "train", 16)
    ood = build_retrieval_examples(43, "ood", 16)
    assert {x.metadata["target_value"] for x in train}.isdisjoint(
        {x.metadata["target_value"] for x in ood}
    )
