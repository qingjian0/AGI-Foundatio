from __future__ import annotations

import torch

from agi_ai.explicit_kv_memory import ExplicitKVMemoryModel, MEMORY_PARAMETER_BUDGET


def test_candidate_c_has_exact_parameter_budget_and_separate_encoders():
    model = ExplicitKVMemoryModel()
    assert model.count_parameters() == MEMORY_PARAMETER_BUDGET == 129_600
    assert model.key_encoder is not model.value_encoder
    assert model.query_encoder is not model.key_encoder
    assert model.value_decoder is not model.value_encoder


def test_candidate_c_writes_distinct_key_and_value_fields_and_reads_logits():
    model = ExplicitKVMemoryModel()
    device = torch.device("cpu")
    memory = model.empty_memory(2, device)
    keys = torch.tensor([[ord("a")], [ord("b")]])
    values = torch.tensor([[ord("X")], [ord("Y")]])
    memory = model.write(memory, keys, values)
    assert memory.shape == (2, 1, 2, 32)
    logits, weights = model.read(memory, keys)
    assert logits.shape == (2, 256)
    assert weights.shape == (2, 1)
    assert torch.isfinite(logits).all()


def test_candidate_c_gradients_reach_all_four_projection_paths():
    model = ExplicitKVMemoryModel()
    device = torch.device("cpu")
    memory = model.empty_memory(2, device)
    keys = torch.tensor([[[ord("a")], [ord("b")]], [[ord("c")], [ord("d")]]])
    values = torch.tensor([[[ord("X")], [ord("Y")]], [[ord("Z")], [ord("W")]]])
    memory = model.write(memory, keys[:, 0, :], values[:, 0, :])
    memory = model.write(memory, keys[:, 1, :], values[:, 1, :])
    queries = torch.tensor([[ord("a")], [ord("c")]])
    logits, _ = model.read(memory, queries)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([ord("X"), ord("Z")]))
    loss.backward()
    for name in ("key_encoder", "query_encoder", "value_encoder", "value_decoder"):
        parameter = dict(model.named_parameters())[f"{name}.weight"]
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_candidate_c_inference_time_value_corruption_changes_multi_slot_read():
    model = ExplicitKVMemoryModel()
    device = torch.device("cpu")
    memory = model.empty_memory(1, device)
    memory = model.write(memory, torch.tensor([[ord("a")]]), torch.tensor([[ord("X")]]))
    memory = model.write(memory, torch.tensor([[ord("b")]]), torch.tensor([[ord("Y")]]))
    query = torch.tensor([[ord("a")]])
    learned_logits, learned_weights = model.read(memory, query, "learned")
    shuffled_logits, shuffled_weights = model.read(memory, query, "shuffled_values")
    assert torch.allclose(learned_weights, shuffled_weights)
    assert not torch.allclose(learned_logits, shuffled_logits)


def test_candidate_c_empty_memory_and_no_write_are_finite():
    model = ExplicitKVMemoryModel()
    memory = model.empty_memory(1, torch.device("cpu"))
    logits, weights = model.read(memory, torch.tensor([[ord("a")]]))
    assert logits.shape == (1, 256)
    assert weights.shape == (1, 0)
    assert torch.isfinite(logits).all()
