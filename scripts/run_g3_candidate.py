"""Run one architecture candidate on the five-task G3 benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from statistics import fmean

import torch
from torch import nn

from agi_ai.architecture_modules import instantiate_candidate
from agi_ai.benchmark import build_suite, build_suite_v2

try:
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates
    from scripts.generate_architecture_candidates_v2 import generate_candidates_v2
    from scripts.run_g1_candidate import (
        _active_parameters_per_token,
        _observed_depths,
        _peak_memory_bytes,
        _set_training_retrieval_index,
        batch_loss,
        evaluate,
    )
except ModuleNotFoundError:
    from compile_architecture_candidates import compile_portfolio
    from generate_architecture_candidates import generate_candidates
    from generate_architecture_candidates_v2 import generate_candidates_v2
    from run_g1_candidate import (
        _active_parameters_per_token,
        _observed_depths,
        _peak_memory_bytes,
        _set_training_retrieval_index,
        batch_loss,
        evaluate,
    )


SEEDS = (17, 29, 43, 71, 101)
TASKS = (
    "delayed_retrieval",
    "compositional_rules",
    "causal_intervention",
    "grid_planning",
    "selective_unknown",
)


def run_candidate(
    candidate_id: str,
    catalog: str,
    seed: int,
    steps: int = 1000,
    batch_size: int = 8,
    examples_per_task: int = 64,
    learning_rate: float = 1e-3,
    max_new_bytes: int = 16,
    device_name: str = "cpu",
    benchmark_version: str = "v0.1",
) -> dict[str, object]:
    if catalog not in {"v1", "v2"}:
        raise ValueError("catalog must be v1 or v2")
    if min(steps, batch_size, examples_per_task, max_new_bytes) < 1:
        raise ValueError("steps, batch size, examples per task, and generation limit must be positive")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device(device_name)

    candidates = generate_candidates_v2() if catalog == "v2" else generate_candidates()
    compiled = compile_portfolio(candidates)
    item = next((row for row in compiled if row["candidate_id"] == candidate_id), None)
    if item is None:
        raise ValueError(f"unknown candidate {candidate_id} in catalog {catalog}")

    if benchmark_version not in {"v0.1", "v0.2"}:
        raise ValueError("benchmark_version must be v0.1 or v0.2")
    suite_builder = build_suite if benchmark_version == "v0.1" else build_suite_v2
    train_examples, ood_examples = suite_builder(seed=seed, examples_per_task=examples_per_task)
    if {row.task for row in train_examples} != set(TASKS):
        raise ValueError("G3 train suite task coverage mismatch")
    if {row.task for row in ood_examples} != set(TASKS):
        raise ValueError("G3 OOD suite task coverage mismatch")
    if len(train_examples) != len(TASKS) * examples_per_task:
        raise ValueError("G3 train suite is not balanced")
    if len(ood_examples) != len(TASKS) * examples_per_task:
        raise ValueError("G3 OOD suite is not balanced")

    dataset_payload = "\n".join(
        f"{row.split}|{row.task}|{row.prompt}|{row.target}"
        for row in (*train_examples, *ood_examples)
    )
    dataset_sha256 = hashlib.sha256(dataset_payload.encode("utf-8")).hexdigest()

    model = instantiate_candidate(item).to(device)
    _set_training_retrieval_index(model, item, train_examples, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    losses: list[float] = []
    processed_tokens = 0
    depth_observations: list[int] = []
    expert_observations: list[int] = []
    started = time.perf_counter()
    model.train()
    for step in range(steps):
        batch = random.choices(train_examples, k=batch_size)
        loss, token_count = batch_loss(model, batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        processed_tokens += token_count
        depth_observations.extend(_observed_depths(model))
        if item["family"] == "mixture_of_experts":
            expert_observations.extend(model.core.last_token_expert_counts)
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            print(json.dumps({
                "candidate_id": candidate_id,
                "seed": seed,
                "step": step + 1,
                "steps": steps,
                "loss": losses[-1],
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)

    train_seconds = time.perf_counter() - started
    _set_training_retrieval_index(model, item, train_examples, device)
    train_metrics, train_depths, train_eval_seconds = evaluate(
        model, train_examples, device, max_new_bytes
    )
    ood_metrics, ood_depths, ood_eval_seconds = evaluate(
        model, ood_examples, device, max_new_bytes
    )
    depth_observations.extend(train_depths)
    depth_observations.extend(ood_depths)
    active_parameters, active_method = _active_parameters_per_token(
        model, item, depth_observations, expert_observations
    )
    total_parameters = model.trainable_parameter_count()
    task_train = train_metrics["per_task"]
    task_ood = ood_metrics["per_task"]
    if set(task_train) != set(TASKS) or set(task_ood) != set(TASKS):
        raise ValueError("G3 evaluation omitted one or more task families")

    return {
        "schema_version": "g3-five-task-v1",
        "catalog": catalog,
        "candidate_id": candidate_id,
        "family": item["family"],
        "factors": item["factors"],
        "seed": seed,
        "protocol": {
            "benchmark": f"cognitive-benchmark-{benchmark_version}",
            "tasks": list(TASKS),
            "steps": steps,
            "batch_size": batch_size,
            "examples_per_task_train": examples_per_task,
            "examples_per_task_ood": examples_per_task,
            "train_examples": len(train_examples),
            "ood_examples": len(ood_examples),
            "learning_rate": learning_rate,
            "optimizer": "AdamW",
            "gradient_clip_norm": 1.0,
            "max_new_bytes": max_new_bytes,
            "dataset_sha256": dataset_sha256,
            "context_length": int(model.context_length),
            "max_prompt_bytes": max(len(row.prompt.encode("utf-8")) for row in (*train_examples, *ood_examples)),
            "moe_aux_loss_weight": 0.01,
        },
        "parameters": {
            "total_trainable": total_parameters,
            "estimated_active_per_token": active_parameters,
            "active_parameter_method": active_method,
            "compiler_formula": int(item["compiled_graph"]["parameter_count"]),
        },
        "train": train_metrics,
        "ood": ood_metrics,
        "optimization": {
            "final_train_loss_nats_per_target_byte": losses[-1],
            "mean_train_loss_last_50_steps": fmean(losses[-50:]),
            "processed_input_tokens": processed_tokens,
            "train_seconds": train_seconds,
            "input_tokens_per_second": processed_tokens / train_seconds if train_seconds else 0.0,
            "train_eval_seconds": train_eval_seconds,
            "ood_eval_seconds": ood_eval_seconds,
            "ood_latency_ms_per_example": 1000.0 * ood_eval_seconds / len(ood_examples),
            "peak_process_memory_bytes": _peak_memory_bytes(),
        },
        "runtime": {
            "mean_observed_dynamic_depth": fmean(depth_observations) if depth_observations else None,
            "mean_observed_active_experts_per_token": (
                fmean(expert_observations) if expert_observations else None
            ),
        },
        "warning": "Five-task synthetic benchmark; narrow operational evidence, not an AGI score.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--catalog", choices=("v1", "v2"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples-per-task", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-new-bytes", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--benchmark-version", choices=("v0.1", "v0.2"), default="v0.1")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = run_candidate(
        candidate_id=args.candidate_id,
        catalog=args.catalog,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        examples_per_task=args.examples_per_task,
        learning_rate=args.learning_rate,
        max_new_bytes=args.max_new_bytes,
        device_name=args.device,
        benchmark_version=args.benchmark_version,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_id": args.candidate_id,
        "seed": args.seed,
        "report": str(args.report),
        "ood_exact_match": report["ood"]["exact_match"],
        "ood_per_task": report["ood"]["per_task"],
    }), flush=True)


if __name__ == "__main__":
    main()
