from __future__ import annotations

import torch
from torch import nn

from agi_ai.benchmark import TaskExample
from scripts.train_unified_cognitive import (
    OBJECTIVE_ARMS,
    balanced_batches,
    candidate_labels,
    objective_loss,
)


def test_objective_arms_are_explicit_and_complete() -> None:
    assert OBJECTIVE_ARMS == ("B0", "B1", "B2", "B3", "B4")


def test_candidate_labels_put_gold_first_and_are_unique() -> None:
    example = TaskExample("causal_intervention", "train", "<Q> <ANSWER>", "1", {})
    labels = candidate_labels(example)
    assert labels[0] == "1"
    assert len(labels) == len(set(labels))


def test_balanced_batches_are_deterministic_and_account_for_bytes() -> None:
    examples = [
        TaskExample("a", "train", "prompt-a", "yes", {}),
        TaskExample("a", "train", "prompt-b", "no", {}),
        TaskExample("b", "train", "prompt-c", "1", {}),
    ]
    batches_a, bytes_a = balanced_batches(examples, 4, 3, 7)
    batches_b, bytes_b = balanced_batches(examples, 4, 3, 7)
    assert batches_a == batches_b
    assert bytes_a == bytes_b
    assert len(batches_a) == 3
    assert all(len(batch) == 4 for batch in batches_a)
    expected = sum(
        len(item.prompt.encode("utf-8")) + len(item.target.encode("utf-8")) + 1
        for batch in batches_a
        for item in batch
    )
    assert bytes_a == expected


def test_candidate_generation_is_stable() -> None:
    example = TaskExample("delayed_retrieval", "train", "<Q> <ANSWER>", "V123456", {})
    assert candidate_labels(example) == candidate_labels(example)


def test_scenario_balancing_equalizes_task_counts() -> None:
    examples = [
        TaskExample("common", "train", f"p{i}", "x", {})
        for i in range(8)
    ] + [
        TaskExample("rare", "train", "rare-prompt", "y", {})
    ]
    batches, _ = balanced_batches(
        examples, batch_size=6, steps=2, seed=19, scenario_balanced=True
    )
    for batch in batches:
        counts = {task: sum(item.task == task for item in batch) for task in ("common", "rare")}
        assert counts["common"] == counts["rare"]



class TinyAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(256, 12)
        self.output = nn.Linear(12, 256)
        self.resets = 0

    def reset(self, batch_size: int, device: torch.device) -> None:
        assert batch_size == 1
        self.resets += 1

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.output(self.embedding(input_ids))


def test_all_objective_arms_produce_finite_differentiable_losses() -> None:
    example = TaskExample(
        "causal_intervention",
        "train",
        "<SCM> Y=AND(X,U) <QUERY> Y <ANSWER>",
        "1",
        {},
    )
    for objective in OBJECTIVE_ARMS:
        adapter = TinyAdapter()
        loss = objective_loss(adapter, example, objective, torch.device("cpu"))
        assert torch.isfinite(loss)
        loss.backward()
        assert any(parameter.grad is not None for parameter in adapter.parameters())
        assert adapter.resets >= 1
