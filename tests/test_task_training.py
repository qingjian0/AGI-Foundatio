from __future__ import annotations

import torch

from agi_ai.benchmark import TaskExample
from agi_ai.foundation import FoundationModel
from scripts.train_task_model import evaluate, example_loss, generate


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


def test_task_selector_keeps_only_requested_family_in_both_splits() -> None:
    from agi_ai.benchmark import build_suite
    from scripts.train_task_model import select_task_examples

    train, ood = build_suite(seed=3, examples_per_task=2)
    selected_train, selected_ood = select_task_examples(train, ood, "delayed_retrieval")
    assert len(selected_train) == len(selected_ood) == 2
    assert {item.task for item in selected_train + selected_ood} == {"delayed_retrieval"}
    assert {item.split for item in selected_train} == {"train"}
    assert {item.split for item in selected_ood} == {"ood"}


def test_task_selector_rejects_missing_family() -> None:
    import pytest

    from agi_ai.benchmark import build_suite
    from scripts.train_task_model import select_task_examples

    train, ood = build_suite(seed=3, examples_per_task=1)
    with pytest.raises(ValueError, match="no examples"):
        select_task_examples(train, ood, "missing_task")


def test_teacher_forced_metrics_localize_byte_errors() -> None:
    from torch import nn

    class FirstByteModel(nn.Module):
        def forward(self, input_ids: torch.Tensor, state: torch.Tensor | None = None):
            logits = torch.full(
                (*input_ids.shape, 256), -10.0, dtype=torch.float32, device=input_ids.device
            )
            logits[..., ord("A")] = 10.0
            if state is None:
                state = torch.zeros((input_ids.shape[0], 1), device=input_ids.device)
            return logits, state

    item = TaskExample("retrieval", "ood", "<ANSWER>", "AB", {})
    result = evaluate(FirstByteModel(), [item], torch.device("cpu"), max_new_bytes=2)
    assert result["exact_match"] == 0.0
    teacher = result["teacher_forced"]
    assert teacher["byte_accuracy"] == 0.5
    assert teacher["per_position"]["0"]["accuracy"] == 1.0
    assert teacher["per_position"]["1"]["accuracy"] == 0.0



def test_checkpoint_payload_is_loadable_with_weights_only(tmp_path) -> None:
    from argparse import Namespace
    from pathlib import Path

    from scripts.train_task_model import checkpoint_payload

    model = FoundationModel()
    args = Namespace(
        candidate="a",
        checkpoint=tmp_path / "model.pt",
        report=tmp_path / "report.json",
        steps=10,
        device="cpu",
    )
    path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint_payload(model, args), path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)

    assert set(loaded) == {"model", "config"}
    assert loaded["config"]["checkpoint"] == str(args.checkpoint)
    assert loaded["config"]["report"] == str(args.report)
    assert loaded["config"]["candidate"] == "a"
