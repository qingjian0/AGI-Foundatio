from __future__ import annotations

import torch
from torch import nn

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


def test_teacher_forcing_alignment_predicts_first_target_from_last_prompt_position() -> None:
    class PositionOracle(nn.Module):
        def forward(self, input_ids: torch.Tensor, state: torch.Tensor | None = None):
            logits = torch.zeros((*input_ids.shape, 256), device=input_ids.device)
            prompt_length = len("<ANSWER>")
            expected = (ord("O"), ord("K"), 10)
            for offset, byte in enumerate(expected):
                logits[:, prompt_length - 1 + offset, byte] = 20.0
            return logits, torch.zeros((input_ids.shape[0], 1), device=input_ids.device)

    item = TaskExample("copy", "train", "<ANSWER>", "OK", {})
    loss = example_loss(PositionOracle(), item, torch.device("cpu"))
    assert float(loss) < 0.001


def test_autoregressive_decoder_stops_before_newline() -> None:
    class FixedCompletionModel(nn.Module):
        def forward(self, input_ids: torch.Tensor, state: torch.Tensor | None = None):
            logits = torch.full((*input_ids.shape, 256), -20.0, device=input_ids.device)
            next_index = 0 if state is None else int(state[0].item())
            token = ord("x") if next_index == 0 else 10
            logits[:, -1, token] = 20.0
            next_state = torch.full((input_ids.shape[0],), next_index + 1, device=input_ids.device)
            return logits, next_state

    result = generate(FixedCompletionModel(), "<ANSWER>", torch.device("cpu"), max_new_bytes=4)
    assert result == "x"
