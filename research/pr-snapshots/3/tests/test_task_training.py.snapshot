from __future__ import annotations

import torch

from agi_ai.benchmark import TaskExample
from agi_ai.foundation import FoundationModel
from scripts.train_task_model import _edit_similarity, evaluate, example_loss, generate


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



def test_edit_similarity_distinguishes_partial_and_exact_answers() -> None:
    assert _edit_similarity("blue", "blue") == 1.0
    assert 0.0 < _edit_similarity("blue", "bl") < 1.0
    assert _edit_similarity("blue", "red") == 0.0


def test_evaluation_exposes_generation_failure_modes() -> None:
    model = FoundationModel()
    examples = [
        TaskExample("one", "ood", "<ANSWER>", "x", {}),
        TaskExample("one", "ood", "<ANSWER>", "y", {}),
    ]
    result = evaluate(model, examples, torch.device("cpu"), max_new_bytes=2)
    task = result["per_task"]["one"]
    assert "mean_edit_similarity" in task
    assert "first_byte_accuracy" in task
    assert "mean_generated_bytes" in task
    assert "newline_stop_rate" in task
    assert len(task["samples"]) == 2
    assert set(task["samples"][0]) == {"prompt", "expected", "predicted"}
