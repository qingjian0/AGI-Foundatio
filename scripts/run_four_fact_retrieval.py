"""Four-fact associative retrieval with held-out fact-order permutations."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from agi_ai.benchmark import TaskExample
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from scripts.train_task_model import evaluate, example_loss_components, generate

VARIANTS = ("recurrent-a", "memory-b", "memory-no-read")
FACTS = (("K00", "A"), ("K01", "Z"), ("K02", "M"), ("K03", "Q"))
TRAIN_ORDERS = ((0, 1, 2, 3), (3, 2, 1, 0))
TEST_ORDERS = ((1, 0, 3, 2), (2, 0, 3, 1), (3, 1, 0, 2), (1, 3, 2, 0))


def configure_reproducible_cpu() -> None:
    """Pin CPU execution settings before creating tensors or starting training."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def runtime_fingerprint() -> dict[str, object]:
    """Capture runtime details needed to interpret cross-run reproducibility."""
    return {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def _make_examples(orders: tuple[tuple[int, ...], ...], split: str) -> list[TaskExample]:
    examples = []
    for order_id, order in enumerate(orders):
        facts = [FACTS[index] for index in order]
        fact_text = ";".join(f"{key}={value}" for key, value in facts)
        for query_key, target in FACTS:
            prompt = f"<FACTS> {fact_text} <QUERY> {query_key} <ANSWER>"
            examples.append(TaskExample(
                task="four-fact-associative-retrieval",
                split=split,
                prompt=prompt,
                target=target,
                metadata={
                    "map_id": "fixed-four-fact-map",
                    "query_key": query_key,
                    "order_id": order_id,
                    "order": list(order),
                },
            ))
    return examples


def build_examples() -> tuple[list[TaskExample], list[TaskExample]]:
    """Build train examples and disjoint held-out permutations of the same map."""
    train = _make_examples(TRAIN_ORDERS, "train")
    test = _make_examples(TEST_ORDERS, "test")
    if {item.prompt for item in train} & {item.prompt for item in test}:
        raise RuntimeError("train and held-out permutation prompts overlap")
    return train, test


def build_model(variant: str) -> nn.Module:
    if variant == "recurrent-a":
        return FoundationModel()
    if variant == "memory-b":
        return FoundationMemoryModel(memory_capacity=256, memory_read_mode="learned")
    if variant == "memory-no-read":
        return FoundationMemoryModel(memory_capacity=256, memory_read_mode="disabled")
    raise ValueError(f"unknown variant: {variant}")


def run_cell(variant: str, seed: int, steps: int, learning_rate: float, output_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cpu")
    train, test = build_examples()
    model = build_model(variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    started = time.perf_counter()
    first_answer_loss = first_stop_loss = 0.0
    final_answer_loss = final_stop_loss = 0.0
    model.train()
    for step in range(steps):
        components = [example_loss_components(model, item, device) for item in train]
        answer_loss = torch.stack([item[0] for item in components]).mean()
        stop_loss = torch.stack([item[1] for item in components]).mean()
        loss = answer_loss + 0.1 * stop_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 0:
            first_answer_loss = float(answer_loss.detach())
            first_stop_loss = float(stop_loss.detach())
        final_answer_loss = float(answer_loss.detach())
        final_stop_loss = float(stop_loss.detach())

    train_metrics = evaluate(model, train, device)
    test_metrics = evaluate(model, test, device)
    per_example = []
    for split, examples in (("train", train), ("heldout_order", test)):
        for item in examples:
            prediction = generate(model, item.prompt, device)
            per_example.append({
                "split": split,
                "query_key": item.metadata["query_key"],
                "order": item.metadata["order"],
                "target": item.target,
                "prediction": prediction,
                "exact_match": prediction == item.target,
            })
    parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    report = {
        "protocol": "four-fact-heldout-permutation-v1",
        "variant": variant,
        "seed": seed,
        "steps": steps,
        "learning_rate": learning_rate,
        "batch_mode": "full",
        "train_examples": len(train),
        "heldout_order_examples": len(test),
        "unique_maps": 1,
        "facts_per_map": len(FACTS),
        "parameter_count": parameters,
        "runtime": runtime_fingerprint(),
        "first_answer_loss": first_answer_loss,
        "final_answer_loss": final_answer_loss,
        "first_stop_loss": first_stop_loss,
        "final_stop_loss": final_stop_loss,
        "train": train_metrics,
        "heldout_order": test_metrics,
        "per_example": per_example,
        "fit_gate_passed": train_metrics["exact_match"] == 1.0,
        "order_generalization_gate_passed": test_metrics["exact_match"] == 1.0,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{variant}-seed-{seed}"
    torch.save({"model": model.state_dict(), "variant": variant, "seed": seed},
               output_dir / f"{stem}.pt")
    (output_dir / f"{stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 71, 101])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/four-fact-retrieval"))
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0 or not args.seeds or not args.variants:
        raise SystemExit("steps, learning rate, seeds, and variants must be positive and non-empty")
    configure_reproducible_cpu()
    reports = [
        run_cell(variant, seed, args.steps, args.learning_rate, args.output_dir)
        for variant in args.variants for seed in args.seeds
    ]
    summary = {
        "protocol": "four-fact-heldout-permutation-v1",
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "runtime": runtime_fingerprint(),
        "cell_count": len(reports),
        "fit_gate_passed_cells": sum(item["fit_gate_passed"] for item in reports),
        "order_generalization_gate_passed_cells": sum(
            item["order_generalization_gate_passed"] for item in reports
        ),
        "mean_train_exact_match": statistics.fmean(item["train"]["exact_match"] for item in reports),
        "mean_heldout_order_exact_match": statistics.fmean(
            item["heldout_order"]["exact_match"] for item in reports
        ),
        "variants": {
            variant: {
                "cells": sum(item["variant"] == variant for item in reports),
                "fit_gate_passed": sum(
                    item["variant"] == variant and item["fit_gate_passed"] for item in reports
                ),
                "order_generalization_gate_passed": sum(
                    item["variant"] == variant and item["order_generalization_gate_passed"]
                    for item in reports
                ),
                "mean_train_exact_match": statistics.fmean(
                    item["train"]["exact_match"] for item in reports if item["variant"] == variant
                ),
                "mean_heldout_order_exact_match": statistics.fmean(
                    item["heldout_order"]["exact_match"] for item in reports
                    if item["variant"] == variant
                ),
            } for variant in args.variants
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
