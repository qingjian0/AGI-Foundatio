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
    torch.save({"model": model.state_dict(), "config": vars(args)}, args.checkpoint)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": str(args.checkpoint), "report": str(args.report), "ood_exact_match": ood_metrics["exact_match"]}), flush=True)


if __name__ == "__main__":
    main()
