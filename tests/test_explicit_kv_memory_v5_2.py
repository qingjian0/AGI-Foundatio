from __future__ import annotations

import torch

from agi_ai.explicit_kv_memory_v5_2 import ExplicitKVMemorySequenceModel


def test_v5_2_keeps_exact_parameter_budget():
    model = ExplicitKVMemorySequenceModel()
    assert model.count_parameters() == 129600


def test_teacher_forced_decoder_shapes_and_backpropagates():
    model = ExplicitKVMemorySequenceModel()
    initial = torch.randn(3, 216, requires_grad=True)
    # Shifted teacher-forcing inputs: start token, then preceding gold bytes.
    inputs = torch.tensor([[0, 65, 66], [0, 67, 68], [0, 69, 70]], dtype=torch.long)
    logits = model.decode_teacher_forced(initial, inputs)
    assert logits.shape == (3, 3, 256)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 256), torch.tensor([65, 66, 0, 67, 68, 0, 69, 70, 0])
    )
    loss.backward()
    assert initial.grad is not None
    assert model.embedding.weight.grad is not None
    assert model.recurrent.grad is not None


def test_greedy_decoder_respects_decode_ceiling():
    model = ExplicitKVMemorySequenceModel()
    initial = torch.randn(2, 216)
    output = model.decode_greedy(initial, max_bytes=5)
    assert output.ndim == 2
    assert output.shape[0] == 2
    assert output.shape[1] <= 6


def test_sequence_read_returns_slot_weights_and_sequences():
    model = ExplicitKVMemorySequenceModel()
    memory = model.empty_memory(2, torch.device("cpu"))
    keys = torch.tensor([[65], [66]], dtype=torch.long)
    values = torch.tensor([[97], [98]], dtype=torch.long)
    memory = model.write(memory, keys, values)
    generated, weights = model.read_sequence(
        memory, torch.tensor([[65], [66]], dtype=torch.long), max_bytes=4
    )
    assert generated.shape[0] == 2
    assert weights.shape == (2, 1)
