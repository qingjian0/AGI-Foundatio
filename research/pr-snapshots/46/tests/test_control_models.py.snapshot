from __future__ import annotations

import torch

from agi_ai.control_models import ByteGRUControl


def test_gru_control_forward_and_parameter_budget() -> None:
    model = ByteGRUControl()
    logits, state = model(torch.tensor([[65, 66, 67]], dtype=torch.long))
    assert logits.shape == (1, 3, 256)
    assert state.shape == (1, 1, 120)
    assert model.count_parameters() == 129_104
    assert abs(model.count_parameters() - 129_600) / 129_600 < 0.01


def test_gru_control_supports_incremental_state() -> None:
    model = ByteGRUControl()
    full, _ = model(torch.tensor([[65, 66]], dtype=torch.long))
    first, state = model(torch.tensor([[65]], dtype=torch.long))
    second, _ = model(torch.tensor([[66]], dtype=torch.long), state=state)
    torch.testing.assert_close(full[:, :1], first)
    torch.testing.assert_close(full[:, 1:], second)
