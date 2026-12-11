from scripts.run_retrieval_ablation import (
    RetrievalAuxiliaryHeads, target_copy_positions,
)


def test_copy_targets_point_only_to_value_bytes_in_prompt():
    prompt = "F:A=12;B=34;C=56;D=78;Q=C <A>"
    assert target_copy_positions(prompt, "56") == [prompt.index("56"), prompt.index("56") + 1]


def test_copy_target_rejects_missing_or_ambiguous_value():
    import pytest
    with pytest.raises(ValueError):
        target_copy_positions("F:A=12;B=34;Q=A <A>", "99")
    with pytest.raises(ValueError):
        target_copy_positions("F:A=12;B=12;Q=A <A>", "12")


def test_auxiliary_heads_emit_position_and_pointer_logits():
    import torch
    heads = RetrievalAuxiliaryHeads(16)
    hidden = torch.randn(1, 24, 16)
    position, pointer = heads(hidden, 20, value_query_start=18, value_length=2)
    assert position.shape == (1, 12)
    assert pointer.shape == (1, 2, 20)
    assert torch.isfinite(position).all()
    assert torch.isfinite(pointer).all()



def test_pointer_queries_are_aligned_to_each_target_value_byte():
    import torch

    heads = RetrievalAuxiliaryHeads(8)
    hidden = torch.randn(1, 16, 8)
    _, pointer = heads(hidden, prompt_length=10, value_query_start=9, value_length=3)
    assert pointer.shape == (1, 3, 10)
    assert not torch.equal(pointer[:, 0], pointer[:, 1])
