from __future__ import annotations

import pytest
import torch

from agi_ai.explicit_kv_memory_overwrite import ExplicitKVOverwriteMemoryModel


def _ids(char: str) -> torch.Tensor:
    return torch.tensor([[ord(char)]], dtype=torch.long)


def test_overwrite_reuses_existing_slot_and_replaces_only_its_value() -> None:
    torch.manual_seed(17)
    model = ExplicitKVOverwriteMemoryModel().eval()
    device = torch.device("cpu")
    memory = model.empty_memory(1, device)
    memory = model.write(memory, _ids("a"), _ids("X"))
    memory = model.write(memory, _ids("b"), _ids("Y"))
    before = memory.clone()

    updated = model.write(memory, _ids("a"), _ids("Z"))

    assert updated.shape == before.shape == (1, 2, 2, 32)
    torch.testing.assert_close(updated[:, :, 0, :], before[:, :, 0, :])
    assert not torch.equal(updated[:, 0, 1, :], before[:, 0, 1, :])
    torch.testing.assert_close(updated[:, 1, 1, :], before[:, 1, 1, :])


def test_new_key_appends_after_overwrite_without_losing_other_slots() -> None:
    torch.manual_seed(19)
    model = ExplicitKVOverwriteMemoryModel().eval()
    device = torch.device("cpu")
    memory = model.empty_memory(1, device)
    memory = model.write(memory, _ids("a"), _ids("X"))
    memory = model.write(memory, _ids("a"), _ids("Z"))
    memory = model.write(memory, _ids("b"), _ids("Y"))
    assert memory.shape == (1, 2, 2, 32)


def test_mixed_append_and_overwrite_batch_is_rejected_explicitly() -> None:
    torch.manual_seed(23)
    model = ExplicitKVOverwriteMemoryModel().eval()
    device = torch.device("cpu")
    memory = model.empty_memory(2, device)
    memory = model.write(
        memory,
        torch.tensor([[ord("a")], [ord("b")]], dtype=torch.long),
        torch.tensor([[ord("X")], [ord("Y")]], dtype=torch.long),
    )
    with pytest.raises(ValueError, match="group rows by write pattern"):
        model.write(
            memory,
            torch.tensor([[ord("a")], [ord("c")]], dtype=torch.long),
            torch.tensor([[ord("Z")], [ord("W")]], dtype=torch.long),
        )


def test_overwrite_model_keeps_exact_candidate_c_parameter_budget() -> None:
    model = ExplicitKVOverwriteMemoryModel()
    assert model.count_parameters() == 129_600
