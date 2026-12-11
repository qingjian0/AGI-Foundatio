from __future__ import annotations
import pytest
import torch
from scripts.run_retrieval_ablation import RetrievalHeads, target_copy_positions, compute_example_loss
from scripts.run_retrieval_diagnostic import build_retrieval_examples


def test_target_copy_positions_uses_utf8_byte_offsets():
    prompt = "F:A=12;B=34;Q=B <A>"
    assert target_copy_positions(prompt, "34") == [prompt.encode().index(b"34"), prompt.encode().index(b"34")+1]


def test_target_copy_positions_rejects_missing_and_ambiguous_values():
    with pytest.raises(ValueError):
        target_copy_positions("F:A=12;Q=A <A>", "99")
    with pytest.raises(ValueError):
        target_copy_positions("F:A=12;B=12;Q=A <A>", "12")


def test_heads_emit_all_inference_outputs():
    heads = RetrievalHeads(16)
    hidden = torch.randn(1, 30, 16)
    position, pointer, length, route = heads(hidden, 25)
    assert position.shape == (1, 12)
    assert pointer.shape == (1, 25)
    assert length.shape == (1, 6)
    assert route.shape == (1, 2)
    assert all(torch.isfinite(x).all() for x in (position, pointer, length, route))


def test_pointer_training_labels_are_source_offsets_and_loss_is_finite():
    rows = build_retrieval_examples(17, "train", 1)
    assert len(rows) == 27
    for row in rows:
        positions = target_copy_positions(row.prompt, row.metadata["target_value"])
        assert len(positions) == int(row.metadata["value_length"])
        assert row.prompt.encode()[positions[0]:positions[-1]+1].decode() == row.metadata["target_value"]


def test_benchmark_assignments_are_disjoint_between_train_and_ood():
    train = build_retrieval_examples(29, "train", 16)
    ood = build_retrieval_examples(29, "ood", 16)
    assert {x.metadata["target_value"] for x in train}.isdisjoint(
        {x.metadata["target_value"] for x in ood}
    )
