from __future__ import annotations

import torch

from agi_ai.explicit_kv_memory_v5_2 import ExplicitKVMemorySequenceModel
from scripts.run_explicit_kv_memory_v5_2 import batch_memory, build_maps


def test_exact_parameter_budget():
    assert ExplicitKVMemorySequenceModel().count_parameters() == 129600

def test_teacher_forcing_shapes_and_gradients():
    model = ExplicitKVMemorySequenceModel()
    initial = torch.randn(3, 216, requires_grad=True)
    inputs = torch.tensor([[0,65,66],[0,67,68],[0,69,70]])
    logits = model.decode_teacher_forced(initial, inputs)
    assert logits.shape == (3,3,256)
    targets = torch.tensor([65,66,0,67,68,0,69,70,0])
    torch.nn.functional.cross_entropy(logits.reshape(-1,256), targets).backward()
    assert initial.grad is not None and model.embedding.weight.grad is not None

def test_greedy_eos_ceiling():
    output = ExplicitKVMemorySequenceModel().decode_greedy(torch.randn(2,216), max_bytes=5)
    assert output.shape[0] == 2 and output.shape[1] <= 6
    assert torch.all((output == 0).any(dim=1))

def test_overwrite_preserves_slot_and_updates_value():
    model = ExplicitKVMemorySequenceModel()
    memory = model.empty_memory(2, torch.device("cpu"))
    keys = torch.tensor([[75,48,48,49],[75,48,48,50]])
    values = torch.tensor([[97,98],[99,100]])
    memory = model.write(memory, keys, values)
    updated = torch.tensor([[101,102],[103,104]])
    memory2 = model.write(memory, keys, updated)
    assert memory2.shape[1] == 1
    assert torch.equal(memory2[:,:,0,:], memory[:,:,0,:])
    assert not torch.equal(memory2[:,:,1,:], memory[:,:,1,:])

def test_variable_utf8_dataset_and_disjoint_hashes():
    train = build_maps(17, "train", (4,), 12)
    ood = build_maps(900018, "ood", (2,4,8), 4)
    assert {x["hash"] for x in train}.isdisjoint({x["hash"] for x in ood})
    assert all(len(x["pairs"]) == 5 for x in train)
    assert any(not x["target"].isascii() for x in train + ood)
    assert all(2 <= len(x["target"].encode("utf-8")) <= 16 for x in train + ood)



def test_no_write_control_uses_empty_memory():
    rows = build_maps(71, "ood", (4,), 2)
    model = ExplicitKVMemorySequenceModel()
    memory, query, _, _, _ = batch_memory(
        model, rows, torch.device("cpu"), write_enabled=False
    )
    assert memory.shape[1] == 0
    logits, weights = model.retrieve(memory, query)
    assert logits.shape == (2, 216)
    assert weights.shape == (2, 0)
