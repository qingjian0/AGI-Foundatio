from __future__ import annotations

import torch

from agi_ai.explicit_kv_memory_overwrite import ExplicitKVOverwriteMemoryModel


def _ids(char: str) -> torch.Tensor:
    return torch.tensor([[ord(char)]], dtype=torch.long)


def test_latest_slot_control_reads_last_slot_independent_of_query():
    torch.manual_seed(29)
    model = ExplicitKVOverwriteMemoryModel().eval()
    memory = model.empty_memory(1, torch.device("cpu"))
    memory = model.write(memory, _ids("a"), _ids("X"))
    memory = model.write(memory, _ids("b"), _ids("Y"))
    memory = model.write(memory, _ids("c"), _ids("Z"))
    logits_a, weights_a = model.read(memory, _ids("a"), read_mode="latest_slot")
    logits_b, weights_b = model.read(memory, _ids("b"), read_mode="latest_slot")
    expected = torch.tensor([[0.0, 0.0, 1.0]])
    torch.testing.assert_close(weights_a, expected)
    torch.testing.assert_close(weights_b, expected)
    torch.testing.assert_close(logits_a, logits_b)


def test_overwrite_changes_exactly_one_value_and_preserves_every_other_bit():
    torch.manual_seed(31)
    model = ExplicitKVOverwriteMemoryModel().eval()
    memory = model.empty_memory(1, torch.device("cpu"))
    for key, value in (("a", "A"), ("b", "B"), ("c", "C")):
        memory = model.write(memory, _ids(key), _ids(value))
    before = memory.clone()
    updated = model.write(memory, _ids("b"), _ids("Z"))
    assert updated.shape == before.shape
    assert torch.equal(updated[:, :, 0, :], before[:, :, 0, :])
    assert torch.equal(updated[:, 0, :, :], before[:, 0, :, :])
    assert torch.equal(updated[:, 2, :, :], before[:, 2, :, :])
    changed_values = (
        updated[:, :, 1, :] != before[:, :, 1, :]
    ).any(dim=-1).sum().item()
    assert changed_values == 1
    assert not torch.equal(updated[:, 1, 1, :], before[:, 1, 1, :])


def test_append_increases_occupancy_once_and_preserves_old_slots_bitwise():
    torch.manual_seed(37)
    model = ExplicitKVOverwriteMemoryModel().eval()
    memory = model.empty_memory(1, torch.device("cpu"))
    memory = model.write(memory, _ids("a"), _ids("A"))
    before = memory.clone()
    appended = model.write(memory, _ids("b"), _ids("B"))
    assert appended.shape[1] == before.shape[1] + 1
    assert torch.equal(appended[:, :-1], before)


def test_latest_slot_control_does_not_change_parameter_budget():
    model = ExplicitKVOverwriteMemoryModel(read_mode="latest_slot")
    assert model.count_parameters() == 129_600

def test_random_value_permutation_control_preserves_normalized_read_weights():
    torch.manual_seed(41)
    model = ExplicitKVOverwriteMemoryModel().eval()
    memory = model.empty_memory(1, torch.device("cpu"))
    for key, value in (("a", "A"), ("b", "B"), ("c", "C"), ("d", "D")):
        memory = model.write(memory, _ids(key), _ids(value))
    logits, weights = model.read(
        memory, _ids("a"), read_mode="permuted_values"
    )
    assert logits.shape == (1, 256)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(1))

def test_consecutive_overwrites_keep_one_slot_and_store_last_value():
    torch.manual_seed(43)
    model = ExplicitKVOverwriteMemoryModel().eval()
    memory = model.empty_memory(1, torch.device("cpu"))
    memory = model.write(memory, _ids("a"), _ids("X"))
    original_key = memory[:, 0, 0, :].clone()
    for value in ("Y", "Z", "W"):
        memory = model.write(memory, _ids("a"), _ids(value))
    expected = model.value_encoder(model._span_state(_ids("W"), "V"))
    assert memory.shape == (1, 1, 2, 32)
    assert torch.equal(memory[:, 0, 0, :], original_key)
    torch.testing.assert_close(memory[:, 0, 1, :], expected)
