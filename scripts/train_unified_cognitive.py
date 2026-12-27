"""Unified B0-B4 trainer for stateful cognitive model adapters.

The runner is an experimental harness. It records exact prompt/target byte
exposure and resets recurrent state between independent examples.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import Tensor, nn

from agi_ai.benchmark import TaskExample
from agi_ai.cognitive_adapters import (
    CandidateAAdapter,
    CandidateBAdapter,
    DenseMAdapter,
    SparseMAdapter,
)

OBJECTIVE_ARMS = ("B0", "B1", "B2", "B3", "B4")


def encode(text: str, device: torch.device) -> Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long, device=device)


def load_jsonl(path: Path) -> list[TaskExample]:
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        examples.append(
            TaskExample(
                task=row["task"],
                split=row["split"],
                prompt=row["prompt"],
                target=row["target"],
                metadata=row.get("metadata", {}),
            )
        )
    return examples


def candidate_labels(example: TaskExample) -> list[str]:
    """Return deterministic task-shaped negatives with the gold label at index 0."""
    gold = example.target
    if example.task in {"compositional_rules", "causal_intervention"}:
        negatives = ["1" if gold == "0" else "0"]
    elif example.task == "selective_unknown":
        negatives = ["UNKNOWN" if gold != "UNKNOWN" else "blue", "red"]
    elif example.task == "delayed_retrieval":
        suffix = gold[1:] if len(gold) > 1 else "000000"
        negatives = [f"V{(int(suffix) + 1) % 900000 + 100000}", "V000000"]
    elif example.task == "grid_planning":
        negatives = ["STAY", "R", "L", "U", "D"]
    elif example.task == "sequential_transition":
        value = int(gold)
        negatives = [str((value + 1) % 16), str((value - 1) % 16)]
    else:
        negatives = ["UNKNOWN", "0", "1"]
    return list(dict.fromkeys([gold, *(item for item in negatives if item != gold)]))


def sequence_nll(adapter: nn.Module, prompt: str, candidate: str, device: torch.device) -> Tensor:
    prompt_ids = encode(prompt, device)
    target_ids = encode(candidate + "\n", device)
    if prompt_ids.numel() == 0 or target_ids.numel() == 0:
        raise ValueError("prompt and candidate must be non-empty")
    adapter.reset(1, device)
    inputs = torch.cat((prompt_ids, target_ids[:-1])).unsqueeze(0)
    logits = adapter(inputs)[0]
    positions = torch.arange(
        prompt_ids.numel() - 1,
        prompt_ids.numel() + target_ids.numel() - 1,
        device=device,
    )
    token_logits = logits.index_select(0, positions)
    return nn.functional.cross_entropy(token_logits, target_ids, reduction="mean")


def objective_loss(
    adapter: nn.Module,
    example: TaskExample,
    objective: str,
    device: torch.device,
) -> Tensor:
    if objective not in OBJECTIVE_ARMS:
        raise ValueError(f"unknown objective arm: {objective}")
    if objective in {"B0", "B1"}:
        return sequence_nll(adapter, example.prompt, example.target, device)

    labels = candidate_labels(example)
    losses = torch.stack(
        [sequence_nll(adapter, example.prompt, label, device) for label in labels]
    )
    scores = -losses
    ranking = nn.functional.cross_entropy(
        scores.unsqueeze(0),
        torch.zeros(1, dtype=torch.long, device=device),
    )
    if objective == "B2":
        return ranking

    generation = losses[0]
    if objective == "B3":
        return ranking + 0.5 * generation

    probabilities = torch.softmax(scores, dim=0)
    confidence = probabilities[0]
    brier = (confidence - 1.0).square()
    return ranking + 0.5 * generation + 0.1 * brier


def balanced_batches(
    examples: list[TaskExample],
    batch_size: int,
    steps: int,
    seed: int,
    *,
    scenario_balanced: bool = True,
) -> tuple[list[list[TaskExample]], int]:
    """Cycle through shuffled queues; never sample with replacement."""
    rng = random.Random(seed)
    by_task: dict[str, list[TaskExample]] = defaultdict(list)
    for item in examples:
        by_task[item.task].append(item)
    if not by_task or any(not items for items in by_task.values()):
        raise ValueError("training data must contain non-empty task groups")
    queues: dict[str, list[TaskExample]] = {}
    positions = dict.fromkeys(by_task, 0)
    for task, items in by_task.items():
        queues[task] = list(items)
        rng.shuffle(queues[task])

    tasks = sorted(queues)
    global_queue = list(examples)
    rng.shuffle(global_queue)
    global_position = 0
    batches: list[list[TaskExample]] = []
    exposure = 0
    task_cursor = 0
    for _ in range(steps):
        batch = []
        while len(batch) < batch_size:
            if scenario_balanced:
                task = tasks[task_cursor % len(tasks)]
                task_cursor += 1
                if positions[task] >= len(queues[task]):
                    queues[task] = list(by_task[task])
                    rng.shuffle(queues[task])
                    positions[task] = 0
                item = queues[task][positions[task]]
                positions[task] += 1
            else:
                if global_position >= len(global_queue):
                    global_queue = list(examples)
                    rng.shuffle(global_queue)
                    global_position = 0
                item = global_queue[global_position]
                global_position += 1
            batch.append(item)
            exposure += len(item.prompt.encode("utf-8")) + len(item.target.encode("utf-8")) + 1
        batches.append(batch)
    return batches, exposure


def make_adapter(name: str) -> nn.Module:
    adapters = {
        "candidate_a": CandidateAAdapter,
        "candidate_b": CandidateBAdapter,
        "dense_m": DenseMAdapter,
        "sparse_m": SparseMAdapter,
    }
    try:
        return adapters[name]()
    except KeyError as error:
        raise ValueError(f"unknown model family: {name}") from error


def train(args: argparse.Namespace) -> dict[str, object]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_examples = load_jsonl(args.data_dir / "train.jsonl")
    dev_examples = load_jsonl(args.data_dir / "dev.jsonl")
    test_examples = load_jsonl(args.data_dir / "test.jsonl")
    ood_examples = load_jsonl(args.data_dir / "ood.jsonl")
    if not train_examples:
        raise ValueError("train split is empty")

    batches, planned_exposure = balanced_batches(
        train_examples,
        args.batch_size,
        args.steps,
        args.seed,
        scenario_balanced=args.objective != "B0",
    )
    adapter = make_adapter(args.model).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.learning_rate)
    started = time.perf_counter()
    observed_exposure = 0
    adapter.model_forward_tokens = 0
    adapter.model_forward_calls = 0
    adapter.train()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable")
        torch.cuda.reset_peak_memory_stats(device)
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    profile = torch.profiler.profile(
        activities=activities,
        record_shapes=False,
        profile_memory=True,
        with_flops=True,
    ) if getattr(args, "profile", False) else nullcontext()
    with profile as profiler:
        for step, batch in enumerate(batches, start=1):
            losses = []
            for example in batch:
                losses.append(objective_loss(adapter, example, args.objective, device))
                observed_exposure += (
                    len(example.prompt.encode("utf-8"))
                    + len(example.target.encode("utf-8"))
                    + 1
                )
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.0)
            optimizer.step()
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(json.dumps({
                    "step": step,
                    "objective": args.objective,
                    "model": args.model,
                    "loss": float(loss.detach().cpu()),
                    "parameters": adapter.parameter_count(),
                    "active_parameters": adapter.active_parameter_count(),
                    "gold_example_bytes_seen": observed_exposure,
                    "input_target_bytes_seen": observed_exposure,
                    "model_forward_tokens": adapter.model_forward_tokens,
                }), flush=True)

    profiler_matmul_flops = sum(
        int(event.flops or 0) for event in profiler.key_averages()
    ) if profiler is not None else None
    elapsed_seconds = time.perf_counter() - started
    peak_cuda_memory_bytes = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )
    report = {
        "model": args.model,
        "objective": args.objective,
        "seed": args.seed,
        "updates": args.steps,
        "batch_size": args.batch_size,
        "train_examples": len(train_examples),
        "dev_examples": len(dev_examples),
        "test_examples": len(test_examples),
        "ood_examples": len(ood_examples),
        "total_parameters": adapter.parameter_count(),
        "active_parameters": adapter.active_parameter_count(),
        "planned_input_target_bytes": planned_exposure,
        "observed_input_target_bytes": observed_exposure,
        "model_forward_tokens": adapter.model_forward_tokens,
        "model_forward_calls": adapter.model_forward_calls,
        "profiler_matmul_flops": profiler_matmul_flops,
        "profiler_flops_scope": (
            "PyTorch profiler FLOP estimates for supported matmul/addmm operations; "
            "does not include all elementwise, embedding lookup, optimizer, or kernel work"
        ),
        "peak_cuda_memory_bytes": peak_cuda_memory_bytes,
        "optimizer": "AdamW",
        "elapsed_seconds": elapsed_seconds,
        "compute_accounting_scope": (
            "Training-only measurement. Compare FLOPs and runtime only on the same "
            "software/hardware/profiler setup; active parameter count is not FLOPs."
        ),
        "routing_metrics_scope": "not aggregated across candidate sequences; use dedicated routing benchmarks for full-run statistics",
        "validation_status": "training report only; run evaluate_unified_cognitive.py for held-out metrics",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": adapter.state_dict(), "config": vars(args)}, args.checkpoint)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("candidate_a", "candidate_b", "dense_m", "sparse_m"), required=True)
    parser.add_argument("--objective", choices=OBJECTIVE_ARMS, default="B0")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--profile", action="store_true", help="Collect supported matmul FLOPs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=Path("unified-task-checkpoint.pt"))
    parser.add_argument("--report", type=Path, default=Path("unified-task-report.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.steps, args.batch_size) < 1:
        raise SystemExit("steps and batch-size must be positive")
    report = train(args)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
