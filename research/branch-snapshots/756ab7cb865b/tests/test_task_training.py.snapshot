from __future__ import annotations

import torch

from agi_ai.benchmark import TaskExample
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from scripts.train_task_model import (
    ANCTaskAdapter,
    evaluate,
    example_loss,
    generate,
)


def test_task_loss_scores_completion_and_backpropagates() -> None:
    model = FoundationModel()
    item = TaskExample("tiny", "train", "<QUERY> 1+1 <ANSWER>", "2", {})
    loss = example_loss(model, item, torch.device("cpu"))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.embedding.weight.grad is not None


def test_generation_returns_utf8_string() -> None:
    model = FoundationModel()
    result = generate(model, "<ANSWER>", torch.device("cpu"), max_new_bytes=3)
    assert isinstance(result, str)


def test_evaluation_reports_task_and_global_accuracy() -> None:
    model = FoundationModel()
    examples = [
        TaskExample("one", "ood", "<ANSWER>", "x", {}),
        TaskExample("two", "ood", "<ANSWER>", "y", {}),
    ]
    result = evaluate(model, examples, torch.device("cpu"), max_new_bytes=1)
    assert result["total"] == 2
    assert set(result["per_task"]) == {"one", "two"}


def test_anc_task_adapter_streams_state_and_backpropagates() -> None:
    model = ANCTaskAdapter(integral_memory=True)
    tokens = torch.randint(0, 256, (1, 9), dtype=torch.long)
    logits, state = model(tokens)
    assert logits.shape == (1, 9, 256)
    next_logits, next_state = model(tokens[:, :1], state=state)
    assert next_logits.shape == (1, 1, 256)
    assert isinstance(next_state, tuple)
    loss = logits.square().mean()
    loss.backward()
    assert model.model.decay_logit.grad is not None


def test_generation_passes_tuple_state_between_tokens() -> None:
    class TupleStateModel(torch.nn.Module):
        def forward(self, tokens, state=None):
            if state is None:
                state = (torch.zeros(1), torch.zeros(1))
            logits = torch.full((1, tokens.shape[1], 256), -1.0)
            logits[..., 10 if state[0].item() >= 1 else 65] = 1.0
            return logits, (state[0] + tokens.shape[1], state[1])

    model = TupleStateModel()
    assert generate(model, "P", torch.device("cpu"), max_new_bytes=3) == "A"


def test_generation_preserves_foundation_memory_state() -> None:
    model = FoundationMemoryModel()
    result = generate(model, "<ANSWER>", torch.device("cpu"), max_new_bytes=2)
    assert isinstance(result, str)
