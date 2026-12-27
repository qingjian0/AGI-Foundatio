"""Supervised trainer and exact-match evaluator for the synthetic task suite.

This is a minimal experimental harness, not an AGI training recipe.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor, nn

from agi_ai.benchmark import TaskExample, build_suite_with_validation
from agi_ai.expanded import AExpandedModel
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel

try:
    from anc_tree_lm import ANCTaskAdapter
except ModuleNotFoundError:
    from scripts.anc_tree_lm import ANCTaskAdapter


def _encode(text: str, device: torch.device) -> Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long, device=device)


def example_loss_components(
    model: nn.Module, example: TaskExample, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Return answer-byte loss and stop-byte loss as separate scalars."""
    target = _encode(example.target, device)
    prompt = _encode(example.prompt, device)
    if prompt.numel() == 0 or target.numel() == 0:
        raise ValueError("prompt and target must be non-empty")
    inputs = torch.cat((prompt, target)).unsqueeze(0)
    logits = model(inputs)[0]
    start = prompt.numel() - 1
    target_logits = logits[0, start : start + target.numel()]
    stop_logits = logits[0, start + target.numel() : start + target.numel() + 1]
    target_loss = nn.functional.cross_entropy(target_logits, target)
    stop_target = torch.tensor([10], dtype=torch.long, device=device)
    stop_loss = nn.functional.cross_entropy(stop_logits, stop_target)
    return target_loss, stop_loss


def example_loss(model: nn.Module, example: TaskExample, device: torch.device) -> Tensor:
    """Teacher-force target bytes; score target only, never the supplied prompt."""
    target = _encode(example.target + "\n", device)
    prompt = _encode(example.prompt, device)
    if prompt.numel() == 0 or target.numel() == 0:
        raise ValueError("prompt and target must be non-empty")
    inputs = torch.cat((prompt, target[:-1])).unsqueeze(0)
    logits = model(inputs)[0]
    target_logits = logits[0, prompt.numel() - 1 : prompt.numel() + target.numel() - 1]
    return nn.functional.cross_entropy(target_logits, target)


@torch.no_grad()
def _generate_with_status(
    model: nn.Module,
    prompt: str,
    device: torch.device,
    max_new_bytes: int = 32,
) -> tuple[str, bool]:
    """Return a greedy completion and whether newline explicitly stopped it."""
    inputs = _encode(prompt, device).unsqueeze(0)
    result = model(inputs)
    logits = result[0][:, -1, :]
    state = result[1]
    carries_memory = len(result) == 3
    memory = result[2] if carries_memory else None
    generated: list[int] = []
    stopped_by_newline = False
    for _ in range(max_new_bytes):
        token = int(logits.argmax(dim=-1).item())
        if token == 10:
            stopped_by_newline = True
            break
        generated.append(token)
        next_input = torch.tensor([[token]], dtype=torch.long, device=device)
        if not carries_memory:
            logits, state = model(next_input, state=state)
        else:
            logits, state, memory = model(next_input, state=state, memory=memory)
        logits = logits[:, -1, :]
    return bytes(generated).decode("utf-8", errors="replace"), stopped_by_newline


@torch.no_grad()
def generate(model: nn.Module, prompt: str, device: torch.device, max_new_bytes: int = 32) -> str:
    """Greedy autoregressive completion; newline is the explicit stop byte."""
    return _generate_with_status(model, prompt, device, max_new_bytes)[0]

@torch.no_grad()
def evaluate(
    model: nn.Module,
    examples: list[TaskExample],
    device: torch.device,
    max_new_bytes: int = 32,
) -> dict[str, object]:
    """Return exact-match accuracy by task and overall."""
    model.eval()
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    similarities: dict[str, list[float]] = defaultdict(list)
    first_byte: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    generated_lengths: dict[str, list[int]] = defaultdict(list)
    stopped: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    samples: dict[str, list[dict[str, str]]] = defaultdict(list)
    position_totals: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    teacher_forced_exact = 0
    target_byte_count = 0
    target_byte_correct = 0
    for example in examples:
        prediction, stopped_by_newline = _generate_with_status(
            model, example.prompt, device, max_new_bytes
        )
        totals[example.task][1] += 1
        totals[example.task][0] += int(prediction == example.target)
        similarities[example.task].append(_edit_similarity(example.target, prediction))
        expected_bytes = example.target.encode("utf-8")
        predicted_bytes = prediction.encode("utf-8")
        first_byte[example.task][1] += int(bool(expected_bytes))
        first_byte[example.task][0] += int(
            bool(expected_bytes) and bool(predicted_bytes)
            and expected_bytes[0] == predicted_bytes[0]
        )
        generated_lengths[example.task].append(len(predicted_bytes))
        stopped[example.task][1] += 1
        stopped[example.task][0] += int(stopped_by_newline)
        if len(samples[example.task]) < 3:
            samples[example.task].append({
                "prompt": example.prompt[:240],
                "expected": example.target,
                "predicted": prediction,
            })
        prompt = _encode(example.prompt, device)
        target = _encode(example.target + "\n", device)
        inputs = torch.cat((prompt, target[:-1])).unsqueeze(0)
        logits = model(inputs)[0]
        target_logits = logits[0, prompt.numel() - 1 : prompt.numel() + target.numel() - 1]
        predicted = target_logits[: len(expected_bytes)].argmax(dim=-1)
        expected = target[: len(expected_bytes)]
        matches = predicted.eq(expected)
        byte_correct = int(matches.sum().item())
        byte_count = len(expected_bytes)
        target_byte_correct += byte_correct
        target_byte_count += byte_count
        teacher_forced_exact += int(byte_correct == byte_count)
        for position, match in enumerate(matches.tolist()):
            position_totals[position][1] += 1
            position_totals[position][0] += int(match)

    per_task = {
        task: {
            "correct": correct,
            "total": total,
            "accuracy": correct / total,
            "mean_edit_similarity": sum(similarities[task]) / total,
            "first_byte_accuracy": (
                first_byte[task][0] / first_byte[task][1]
                if first_byte[task][1] else 0.0
            ),
            "mean_generated_bytes": sum(generated_lengths[task]) / total,
            "newline_stop_rate": stopped[task][0] / stopped[task][1],
            "samples": samples[task],
        }
        for task, (correct, total) in sorted(totals.items())
    }
    correct = sum(values[0] for values in totals.values())
    total = sum(values[1] for values in totals.values())
    return {
        "exact_match": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "per_task": per_task,
        "teacher_forced": {
            "exact_match": teacher_forced_exact / total if total else 0.0,
            "byte_accuracy": target_byte_correct / target_byte_count if target_byte_count else 0.0,
            "correct_bytes": target_byte_correct,
            "total_bytes": target_byte_count,
            "per_position": {
                str(position): {
                    "correct": values[0],
                    "total": values[1],
                    "accuracy": values[0] / values[1],
                }
                for position, values in sorted(position_totals.items())
            },
        },
    }


def _edit_similarity(expected: str, actual: str) -> float:
    """Return normalized Levenshtein similarity for short generated answers."""
    previous = list(range(len(actual) + 1))
    for row, expected_byte in enumerate(expected, start=1):
        current = [row]
        for column, actual_byte in enumerate(actual, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (expected_byte != actual_byte),
            ))
        previous = current
    denominator = max(len(expected), len(actual), 1)
    return 1.0 - previous[-1] / denominator


def select_task_examples(
    train_examples: list[TaskExample],
    ood_examples: list[TaskExample],
    task: str | None,
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Select one task family while preserving its original train/OOD split."""
    if task is None:
        return train_examples, ood_examples
    train = [item for item in train_examples if item.task == task]
    ood = [item for item in ood_examples if item.task == task]
    if not train or not ood:
        raise ValueError(f"task has no examples in both splits: {task}")
    return train, ood


def limit_examples_per_task(examples: list[TaskExample], limit: int) -> list[TaskExample]:
    """Keep a deterministic prefix of each task family for nested data-size curves."""
    if limit < 1:
        raise ValueError("per-task example limit must be positive")
    counts: dict[str, int] = defaultdict(int)
    selected = []
    for item in examples:
        if counts[item.task] < limit:
            selected.append(item)
            counts[item.task] += 1
    return selected


def checkpoint_payload(model: nn.Module, args: argparse.Namespace) -> dict[str, object]:
    """Build a weights_only-compatible checkpoint with primitive config values."""
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    return {"model": model.state_dict(), "config": config}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("a", "b", "a-expanded", "anc", "anc-cim", "anc-control"), required=True)
    parser.add_argument(
        "--task",
        choices=(
            "delayed_retrieval", "compositional_rules", "causal_intervention",
            "grid_planning", "selective_unknown", "causal_identifiability",
        ),
        help="Optionally isolate one task family for controlled overfit diagnostics.",
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples-per-task", type=int, default=128)
    parser.add_argument(
        "--retrieval-distractors", type=int, default=8,
        help="Number of irrelevant facts in delayed-retrieval prompts.",
    )
    parser.add_argument("--memory-read-mode", choices=("learned", "disabled", "shuffled_values"),
                        default="learned")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--recurrent-gain", type=float, default=1.0,
        help="Fixed non-trainable multiplier on recurrent state and memory paths.",
    )
    parser.add_argument(
        "--memory-capacity", type=int, default=128,
        help="Candidate B FIFO state-memory capacity in byte-steps; runtime-only.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-bytes", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path, default=Path("task-checkpoint.pt"))
    parser.add_argument("--report", type=Path, default=Path("task-evaluation.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.steps, args.batch_size, args.examples_per_task, args.max_new_bytes) < 1:
        raise SystemExit("steps, batch-size, examples-per-task, and max-new-bytes must be positive")
    if args.candidate != "b" and args.memory_read_mode != "learned":
        raise SystemExit("memory read ablations require candidate b")
    if args.retrieval_distractors < 0:
        raise SystemExit("retrieval-distractors must be non-negative")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_examples, validation_examples, ood_examples = build_suite_with_validation(
        args.seed,
        args.examples_per_task,
        retrieval_distractors=args.retrieval_distractors,
        include_causal=args.task == "causal_identifiability",
    )
    if args.task:
        train_examples = [item for item in train_examples if item.task == args.task]
        validation_examples = [item for item in validation_examples if item.task == args.task]
        ood_examples = [item for item in ood_examples if item.task == args.task]
    if not train_examples or not validation_examples or not ood_examples:
        raise SystemExit("the selected task produced an empty train, validation, or OOD split")
    if args.candidate == "a":
        model: nn.Module = FoundationModel(recurrent_gain=args.recurrent_gain)
    elif args.candidate == "b":
        model = FoundationMemoryModel(
            memory_capacity=args.memory_capacity,
            memory_read_mode=args.memory_read_mode,
            recurrent_gain=args.recurrent_gain,
        )
    elif args.candidate == "a-expanded":
        model = AExpandedModel(recurrent_gain=args.recurrent_gain)
    else:
        if args.recurrent_gain != 1.0:
            raise SystemExit("recurrent-gain applies only to Foundation models")
        model = ANCTaskAdapter(
            integral_memory=args.candidate == "anc-cim",
            affine_control=args.candidate == "anc-control",
        )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    started = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        batch = random.choices(train_examples, k=args.batch_size)
        losses = [example_loss(model, item, device) for item in batch]
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(json.dumps({
                "step": step,
                "loss_nats_per_target_byte": float(loss.detach().cpu()),
                "candidate": args.candidate,
                "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)

    train_metrics = evaluate(model, train_examples, device, args.max_new_bytes)
    validation_metrics = evaluate(model, validation_examples, device, args.max_new_bytes)
    ood_metrics = evaluate(model, ood_examples, device, args.max_new_bytes)
    report = {
        "candidate": args.candidate,
        "seed": args.seed,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "recurrent_gain": args.recurrent_gain,
        "memory_capacity": getattr(model, "memory_capacity", None),
        "memory_read_mode": getattr(model, "memory_read_mode", None),
        "retrieval_distractors": args.retrieval_distractors,
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "ood_examples": len(ood_examples),
        "train": train_metrics,
        "validation": validation_metrics,
        "ood": ood_metrics,
        "elapsed_seconds": time.perf_counter() - started,
        "warning": "Single-seed synthetic pilot; not evidence of general intelligence.",
    }
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload(model, args), args.checkpoint)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": str(args.checkpoint), "report": str(args.report), "ood_exact_match": ood_metrics["exact_match"]}), flush=True)


if __name__ == "__main__":
    main()
