"""Factorized retrieval diagnostic: separate key localization from value copying."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import torch
from torch import nn

from agi_ai.architecture_modules import instantiate_candidate
from agi_ai.benchmark import TaskExample

try:
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates
    from scripts.generate_architecture_candidates_v2 import generate_candidates_v2
    from scripts.run_g1_candidate import _set_training_retrieval_index, batch_loss, generate
except ModuleNotFoundError:
    from compile_architecture_candidates import compile_portfolio
    from generate_architecture_candidates import generate_candidates
    from generate_architecture_candidates_v2 import generate_candidates_v2
    from run_g1_candidate import _set_training_retrieval_index, batch_loss, generate

FACT_COUNTS = (4, 8, 12)
POSITIONS = ("front", "middle", "end")
VALUE_LENGTHS = (2, 4, 6)
SEEDS = (17, 29, 43)
CANDIDATES = {"EPI-005": "v1", "V2-024": "v2"}
POSITION_RE = re.compile(r"^P([0-9A-B])")
VALUE_RE = re.compile(r"V([0-9]+)$")

def parse_prediction(prediction: str) -> tuple[str | None, str | None]:
    """Parse localization and copied value independently."""
    position_match = POSITION_RE.search(prediction)
    value_match = VALUE_RE.search(prediction)
    return (
        position_match.group(1) if position_match else None,
        value_match.group(1) if value_match else None,
    )

def _value_bounds(length: int, split: str) -> tuple[int, int]:
    upper = 10 ** length
    midpoint = upper // 2
    return (0, midpoint) if split == "train" else (midpoint, upper)

def build_retrieval_examples(seed: int, split: str, examples_per_condition: int = 32) -> list[TaskExample]:
    """Build matched splits with disjoint target-value namespaces."""
    if split not in {"train", "ood"}:
        raise ValueError("split must be train or ood")
    if examples_per_condition < 1:
        raise ValueError("examples_per_condition must be positive")
    rng = random.Random(seed + (0 if split == "train" else 1_000_003))
    examples = []
    for fact_count in FACT_COUNTS:
        for position_name in POSITIONS:
            for value_length in VALUE_LENGTHS:
                target_position = (0 if position_name == "front" else
                                   fact_count // 2 if position_name == "middle" else
                                   fact_count - 1)
                low, high = _value_bounds(value_length, split)
                for _ in range(examples_per_condition):
                    values = rng.sample(range(low, high), fact_count)
                    keys = rng.sample("0123456789ABCDEF", fact_count)
                    facts = [f"{key}={value:0{value_length}d}" for key, value in zip(keys, values)]
                    target_key = keys[target_position]
                    prompt = f"F:{';'.join(facts)};Q={target_key} <A>"
                    target_value = f"{values[target_position]:0{value_length}d}"
                    target = f"P{target_position:X}V{target_value}"
                    examples.append(TaskExample(
                        "retrieval_diagnostic", split, prompt, target,
                        {"fact_count": str(fact_count), "target_position": position_name,
                         "target_index": str(target_position), "target_key": target_key,
                         "value_length": str(value_length), "target_value": target_value},
                    ))
    return examples

def _metrics(model: nn.Module, examples: list[TaskExample], device: torch.device, max_new_bytes: int = 12) -> dict[str, object]:
    totals = defaultdict(lambda: [0, 0, 0, 0, 0])
    condition_examples = defaultdict(int)
    for example in examples:
        prediction, _ = generate(model, example.prompt, device, max_new_bytes)
        predicted_position, predicted_value = parse_prediction(prediction)
        target_position = f"{int(example.metadata['target_index']):X}"
        localization = predicted_position == target_position
        value_copy = predicted_value == example.metadata["target_value"]
        joint = prediction == example.target
        byte_correct = sum(a == b for a, b in zip(prediction, example.target))
        byte_total = max(len(prediction), len(example.target))
        key = "/".join((example.metadata["fact_count"], example.metadata["target_position"], example.metadata["value_length"]))
        row = totals[key]
        row[0] += int(localization); row[1] += int(value_copy); row[2] += int(joint)
        row[3] += byte_correct; row[4] += byte_total
        condition_examples[key] += 1
    by_condition = {}
    for key, row in sorted(totals.items()):
        count = condition_examples[key]
        by_condition[key] = {
            "examples": count, "key_localization_accuracy": row[0] / count,
            "value_copy_exact_match": row[1] / count, "joint_exact_match": row[2] / count,
            "byte_accuracy": row[3] / row[4] if row[4] else 0.0,
        }
    count = len(examples)
    all_rows = list(totals.values())
    return {
        "examples": count,
        "key_localization_accuracy": sum(v[0] for v in all_rows) / count,
        "value_copy_exact_match": sum(v[1] for v in all_rows) / count,
        "joint_exact_match": sum(v[2] for v in all_rows) / count,
        "byte_accuracy": sum(v[3] for v in all_rows) / sum(v[4] for v in all_rows),
        "by_condition": by_condition,
    }

def run(candidate_id: str, catalog: str, seed: int, steps: int = 2000, batch_size: int = 8,
        examples_per_condition: int = 32, learning_rate: float = 1e-3, device_name: str = "cpu") -> dict[str, object]:
    if catalog not in {"v1", "v2"} or CANDIDATES.get(candidate_id) != catalog:
        raise ValueError("candidate/catalog is not in the diagnostic shortlist")
    if min(steps, batch_size, examples_per_condition) < 1:
        raise ValueError("steps, batch size, and examples per condition must be positive")
    random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    device = torch.device(device_name)
    candidates = generate_candidates_v2() if catalog == "v2" else generate_candidates()
    item = next(row for row in compile_portfolio(candidates) if row["candidate_id"] == candidate_id)
    train = build_retrieval_examples(seed, "train", examples_per_condition)
    ood = build_retrieval_examples(seed, "ood", examples_per_condition)
    model = instantiate_candidate(item).to(device)
    context_length = int(model.context_length)
    max_prompt = max(len(row.prompt.encode("utf-8")) for row in train + ood)
    if max_prompt > context_length:
        raise ValueError(f"prompt length {max_prompt} exceeds candidate context {context_length}")
    payload = "\n".join(f"{x.split}|{x.prompt}|{x.target}" for x in train + ood)
    dataset_sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    _set_training_retrieval_index(model, item, train, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    started = time.perf_counter(); model.train(); losses = []
    for step in range(steps):
        batch = random.choices(train, k=batch_size)
        loss, _ = batch_loss(model, batch, device)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == steps:
            print(json.dumps({"candidate_id": candidate_id, "seed": seed, "step": step + 1,
                              "steps": steps, "loss": losses[-1]}), flush=True)
    train_seconds = time.perf_counter() - started
    _set_training_retrieval_index(model, item, train, device); model.eval()
    train_metrics = _metrics(model, train, device)
    ood_metrics = _metrics(model, ood, device)
    return {
        "schema_version": "retrieval-diagnostic-v1", "candidate_id": candidate_id,
        "catalog": catalog, "family": item["family"], "seed": seed,
        "protocol": {"steps": steps, "batch_size": batch_size,
            "examples_per_condition": examples_per_condition, "condition_count": 27,
            "train_examples": len(train), "ood_examples": len(ood),
            "fact_counts": list(FACT_COUNTS), "positions": list(POSITIONS),
            "value_lengths": list(VALUE_LENGTHS), "context_length": context_length,
            "max_prompt_bytes": max_prompt, "dataset_sha256": dataset_sha256},
        "parameters": model.trainable_parameter_count(), "train": train_metrics, "ood": ood_metrics,
        "optimization": {"train_seconds": train_seconds, "final_train_loss": losses[-1],
                         "mean_last_50_loss": fmean(losses[-50:])},
        "warning": "Factorized synthetic retrieval diagnostic; not a general intelligence measurement.",
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", choices=tuple(CANDIDATES), required=True)
    parser.add_argument("--catalog", choices=("v1", "v2"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples-per-condition", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.candidate_id, args.catalog, args.seed, args.steps, args.batch_size,
                 args.examples_per_condition, args.learning_rate, args.device)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate_id": args.candidate_id, "seed": args.seed,
                      "train": report["train"]["joint_exact_match"],
                      "ood": report["ood"]["joint_exact_match"], "report": str(args.report)}), flush=True)

if __name__ == "__main__":
    main()
