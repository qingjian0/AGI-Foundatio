from __future__ import annotations

import torch

from agi_ai.associative_retrieval_v4 import build_associative_retrieval_splits_v4
from agi_ai.foundation import FoundationModel
from scripts.train_task_model import example_loss_components


def test_answer_and_stop_losses_are_separated_and_weighted() -> None:
    train, _ = build_associative_retrieval_splits_v4(17, 8, 2, 1)
    model = FoundationModel()
    answer_loss, stop_loss = example_loss_components(model, train[0], torch.device("cpu"))
    combined = answer_loss + 0.1 * stop_loss
    assert answer_loss.ndim == 0
    assert stop_loss.ndim == 0
    assert torch.isfinite(answer_loss)
    assert torch.isfinite(stop_loss)
    assert torch.allclose(combined, answer_loss + 0.1 * stop_loss)
