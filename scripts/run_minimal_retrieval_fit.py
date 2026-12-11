""""Minimal fixed-map associative retrieval fit diagnostic."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from agi_ai.benchmark import TaskExample
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel

try:
    # Direct execution: python scripts/run_minimal_retrieval_fit.py
    from train_task_model import evaluate, example_loss_components
except ModuleNotFoundError:
    # Module execution: python -m scripts.run_minimal_retrieval_fit / pytest import.
    from scripts.train_task_model import evaluate, example_loss_components

VARIANTS = ("recurrent-a", "memory-b", "memory-no-read")


def build_minimal_map_examples() -> list[TaskExample]:
    """Return every key query for one fixed two-fact map in both fact orders."""
    mapping = {"K00": "A", "K01": "Z"}
    examples: list[TaskExample] = []
    for query_key, target in mapping.items():
        for facts in (list(mapping.items()), list(reversed(mapping.items()))):
            prompt = (
                "<FACTS> "
                + ";".join(f"{key}={value}" for key, value in facts)
                + f" <QUERY> {query_key} <ANSWER>"
            )
            examples.append(TaskExample(
                task="minimal_associative_retrieval",
                split="train",
                prompt=prompt,
                target=target,
                metadata={"map_id": "fixed-two-fact-map", "query_key": query_key},
            ))
    if len({item.prompt for item in examples}) != 4:
        raise RuntimeError("minimal map must contain four distinct prompts")
    return examples


def build_model(variant: str) -> nn.Module:
    if variant == "recurrent-a":
        return FoundationModel()
    if variant == "memory-b":
        return FoundationMemoryModel(memory_capacity=256, memory_read_mode="learned")
    if variant == "memory-no-read":
        return FoundationMemoryModel(memory_capacity=256, memory_read_mode="disabled")
    raise ValueError(f"unknown variant: {variant}")


def run_cell(variant: str, seed: int, steps: int, output_dir: Path) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    examples = build_minimal_map_examples()
    model = build_model(variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    first_answer_loss = final_answer_loss = 0.0
    first_stop_loss = final_stop_loss = 0.0
    started = time.perf_counter()
    model.train()
    for step in range(steps):
        batch = random.choices(examples, k=4)
        components = [example_loss_components(model, item, device) for item in batch]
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

    metrics = evaluate(model, examples, device)
    parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    report = {
        "protocol": "minimal-fixed-map-two-fact-fit-v1",
        "variant": variant,
        "seed": seed,
        "steps": steps,
        "train_examples": len(examples),
        "unique_maps": 1,
        "unique_queries": 2,
        "parameter_count": parameters,
        "first_answer_loss": first_answer_loss,
        "final_answer_loss": final_answer_loss,
        "first_stop_loss": first_stop_loss,
        "final_stop_loss": final_stop_loss,
        "train": metrics,
        "fit_gate_passed": metrics["exact_match"] == 1.0,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{variant}-seed-{seed}"
    torch.save({"model": model.state_dict(), "variant": variant, "seed": seed}, output_dir / f"{stem}.pt")
    (output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/minimal-retrieval-fit"))
    args = parser.parse_args()
    if args.steps < 1 or not args.seeds or not args.variants:
        raise SystemExit("steps, seeds, and variants must be non-empty and positive")
    reports = [
        run_cell(variant, seed, args.steps, args.output_dir)
        for variant in args.variants
        for seed in args.seeds
    ]
    summary = {
        "protocol": "minimal-fixed-map-two-fact-fit-v1",
        "cell_count": len(reports),
        "fit_gate_passed_cells": sum(item["fit_gate_passed"] for item in reports),
        "mean_train_exact_match": statistics.fmean(item["train"]["exact_match"] for item in reports),
        "variants": {
            variant: {
                "cells": sum(item["variant"] == variant for item in reports),
                "fit_gate_passed": sum(item["variant"] == variant and item["fit_gate_passed"] for item in reports),
                "mean_train_exact_match": statistics.fmean(
                    item["train"]["exact_match"] for item in reports if item["variant"] == variant
                ),
            }
            for variant in args.variants
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
