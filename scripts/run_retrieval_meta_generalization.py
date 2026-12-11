"""Meta-generalization benchmark for in-context key/value retrieval.

Train and test maps use disjoint key/value assignments. Every prompt contains
the complete map and asks for one key; no target value is included in the query.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

from agi_ai.benchmark import TaskExample
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from scripts.train_task_model import evaluate, example_loss_components, generate

VARIANTS = ("recurrent-a", "memory-b", "memory-no-read")
KEYS = ("K00", "K01", "K02", "K03")
VALUES = tuple("ABCDEFGHJKLMNPQR")


def build_map_split(
    seed: int,
    map_count: int,
    split: str,
) -> list[TaskExample]:
    """Build disjoint random four-fact maps, with all four keys queried per map."""
    if map_count < 1:
        raise ValueError("map_count must be positive")
    rng = random.Random(seed)
    examples: list[TaskExample] = []
    seen_maps: set[tuple[tuple[str, str], ...]] = set()
    for map_index in range(map_count):
        selected = rng.sample(VALUES, len(KEYS))
        pairs = tuple(zip(KEYS, selected, strict=True))
        if pairs in seen_maps:
            raise RuntimeError("duplicate map generated within split")
        seen_maps.add(pairs)
        map_id = f"{split}-{map_index:04d}"
        for query_key, target in pairs:
            facts = list(pairs)
            rng.shuffle(facts)
            prompt = (
                "<FACTS> "
                + ";".join(f"{key}={value}" for key, value in facts)
                + f" <QUERY> {query_key} <ANSWER>"
            )
            examples.append(TaskExample(
                task="meta_associative_retrieval",
                split=split,
                prompt=prompt,
                target=target,
                metadata={"map_id": map_id, "query_key": query_key},
            ))
    return examples


def build_model(variant: str) -> nn.Module:
    if variant == "recurrent-a":
        return FoundationModel()
    if variant == "memory-b":
        return FoundationMemoryModel(memory_capacity=256, memory_read_mode="learned")
    if variant == "memory-no-read":
        return FoundationMemoryModel(memory_capacity=256, memory_read_mode="disabled")
    raise ValueError(f"unknown variant: {variant}")


def run_cell(
    variant: str,
    seed: int,
    train: list[TaskExample],
    ood: list[TaskExample],
    steps: int,
    batch_size: int,
    learning_rate: float,
    output_dir: Path,
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = build_model(variant).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameters != 129_600:
        raise RuntimeError(f"parameter budget mismatch: {parameters}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    started = time.perf_counter()
    first_answer_loss = final_answer_loss = 0.0
    first_stop_loss = final_stop_loss = 0.0
    model.train()
    for step in range(steps):
        batch = random.choices(train, k=batch_size)
        components = [
            example_loss_components(model, item, device) for item in batch
        ]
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

    train_metrics = evaluate(model, train, device, max_new_bytes=2)
    ood_metrics = evaluate(model, ood, device, max_new_bytes=2)
    by_map: dict[str, list[TaskExample]] = defaultdict(list)
    for item in ood:
        by_map[item.metadata["map_id"]].append(item)
    map_rows = []
    for map_id, examples in sorted(by_map.items()):
        result = evaluate(model, examples, device, max_new_bytes=2)
        map_rows.append({
            "map_id": map_id,
            "queries": len(examples),
            "correct": result["correct"],
            "total": result["total"],
            "exact_match": result["exact_match"],
        })
    per_example = []
    for item in ood:
        prediction = generate(model, item.prompt, device, max_new_bytes=2)
        per_example.append({
            "map_id": item.metadata["map_id"],
            "query_key": item.metadata["query_key"],
            "target": item.target,
            "prediction": prediction,
            "exact_match": prediction == item.target,
        })
    report = {
        "protocol": "meta-associative-retrieval-four-fact-v1",
        "variant": variant,
        "seed": seed,
        "train_maps": len({x.metadata["map_id"] for x in train}),
        "train_examples": len(train),
        "ood_maps": len(by_map),
        "ood_examples": len(ood),
        "facts_per_map": len(KEYS),
        "unique_value_alphabet": len(VALUES),
        "train_map_hashes": len({
            tuple(sorted(x.prompt.split("<FACTS> ", 1)[1].split(" <QUERY>", 1)[0].split(";")))
            for x in train[::len(KEYS)]
        }),
        "parameter_count": parameters,
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "first_answer_loss": first_answer_loss,
        "final_answer_loss": final_answer_loss,
        "first_stop_loss": first_stop_loss,
        "final_stop_loss": final_stop_loss,
        "train": train_metrics,
        "ood": ood_metrics,
        "ood_map_macro_exact_match": statistics.fmean(
            row["exact_match"] for row in map_rows
        ),
        "ood_by_map": map_rows,
        "ood_per_example": per_example,
        "random_fact_value_baseline": 1 / len(KEYS),
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{variant}-seed-{seed}"
    torch.save(
        {"model": model.state_dict(), "variant": variant, "seed": seed},
        output_dir / f"{stem}.pt",
    )
    (output_dir / f"{stem}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 71, 101])
    parser.add_argument("--train-maps", type=int, default=64)
    parser.add_argument("--ood-maps", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/retrieval-meta-generalization")
    )
    args = parser.parse_args()
    if min(args.train_maps, args.ood_maps, args.steps, args.batch_size) < 1:
        raise SystemExit("map counts, steps, and batch size must be positive")
    if not args.seeds or not args.variants:
        raise SystemExit("seeds and variants must be non-empty")
    train = build_map_split(1701, args.train_maps, "train")
    ood = build_map_split(2903, args.ood_maps, "ood")
    def map_signature(item: TaskExample) -> tuple[tuple[str, str], ...]:
        facts = item.prompt.split("<FACTS> ", 1)[1].split(" <QUERY>", 1)[0]
        return tuple(sorted(tuple(part.split("=")) for part in facts.split(";")))

    train_maps = {map_signature(item) for item in train[::len(KEYS)]}
    ood_maps = {map_signature(item) for item in ood[::len(KEYS)]}
    if train_maps & ood_maps:
        raise RuntimeError("train and OOD maps must be disjoint")
    reports = [
        run_cell(
            variant, seed, train, ood, args.steps, args.batch_size,
            args.learning_rate, args.output_dir,
        )
        for variant in args.variants
        for seed in args.seeds
    ]
    summary = {
        "protocol": "meta-associative-retrieval-four-fact-v1",
        "train_maps": args.train_maps,
        "train_examples": len(train),
        "ood_maps": args.ood_maps,
        "ood_examples": len(ood),
        "facts_per_map": len(KEYS),
        "random_fact_value_baseline": 1 / len(KEYS),
        "cell_count": len(reports),
        "variants": {
            variant: {
                "cells": sum(x["variant"] == variant for x in reports),
                "train_exact_mean": statistics.fmean(
                    x["train"]["exact_match"] for x in reports if x["variant"] == variant
                ),
                "ood_exact_mean": statistics.fmean(
                    x["ood"]["exact_match"] for x in reports if x["variant"] == variant
                ),
                "ood_map_macro_mean": statistics.fmean(
                    x["ood_map_macro_exact_match"] for x in reports
                    if x["variant"] == variant
                ),
            }
            for variant in args.variants
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
