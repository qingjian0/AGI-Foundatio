"""Train and evaluate exact-budget explicit KV episodic memory."""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.explicit_kv_retrieval import build_explicit_kv_splits
from agi_ai.explicit_kv_memory import ExplicitKVMemoryModel, MEMORY_PARAMETER_BUDGET


FACT_RE = re.compile(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>")
QUERY_RE = re.compile(r"<QUERY>(.)<ANSWER>$")


def parse_example(example):
    facts = FACT_RE.findall(example.prompt)
    query = QUERY_RE.search(example.prompt)
    if query is None or not facts:
        raise ValueError("malformed explicit KV example")
    return facts, query.group(1), example.target, example.metadata["map_id"]


def encode_batch(rows, device):
    facts = [row[0] for row in rows]
    queries = torch.tensor([[ord(row[1])] for row in rows], dtype=torch.long, device=device)
    targets = torch.tensor([ord(row[2]) for row in rows], dtype=torch.long, device=device)
    keys = torch.tensor(
        [[[ord(key)] for key, _ in mapping] for mapping in facts],
        dtype=torch.long, device=device,
    )
    values = torch.tensor(
        [[[ord(value)] for _, value in mapping] for mapping in facts],
        dtype=torch.long, device=device,
    )
    return keys, values, queries, targets


def grouped_rows(examples):
    groups = defaultdict(list)
    for example in examples:
        row = parse_example(example)
        groups[len(row[0])].append(row)
    return [groups[n] for n in sorted(groups)]


def run_group(model, rows, device, read_mode=None):
    keys, values, queries, targets = encode_batch(rows, device)
    memory = model.empty_memory(len(rows), device)
    for slot in range(keys.shape[1]):
        memory = model.write(memory, keys[:, slot, :], values[:, slot, :])
    if read_mode == "no_write":
        memory = model.empty_memory(len(rows), device)
    logits, weights = model.read(memory, queries, read_mode=read_mode)
    loss = F.cross_entropy(logits, targets)
    predictions = logits.argmax(dim=-1)
    return loss, predictions, targets, weights


def evaluate(model, examples, device, read_mode=None):
    model.eval()
    total = correct = 0
    by_map = defaultdict(lambda: [0, 0])
    with torch.no_grad():
        for rows in grouped_rows(examples):
            _, predictions, targets, _ = run_group(model, rows, device, read_mode)
            for row, prediction, target in zip(rows, predictions.tolist(), targets.tolist()):
                ok = int(prediction == target)
                correct += ok
                total += 1
                by_map[row[3]][0] += ok
                by_map[row[3]][1] += 1
    map_scores = [good / count for good, count in by_map.values()]
    return {
        "exact_match": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "map_macro_exact": statistics.fmean(map_scores) if map_scores else 0.0,
        "map_count": len(by_map),
        "per_map": {
            key: {"correct": good, "total": count, "exact_match": good / count}
            for key, (good, count) in sorted(by_map.items())
        },
    }


def run_cell(seed, mode, steps, learning_rate, output_dir, train, ood):
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = ExplicitKVMemoryModel(read_mode=mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    train_groups = grouped_rows(train)
    started = time.perf_counter()
    model.train()
    first_loss = final_loss = None
    for step in range(1, steps + 1):
        losses = [run_group(model, rows, device, mode)[0] for rows in train_groups]
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        first_loss = float(loss.detach()) if first_loss is None else first_loss
        final_loss = float(loss.detach())
    train_metrics = evaluate(model, train, device, mode)
    ood_metrics = evaluate(model, ood, device, mode)
    report = {
        "protocol": "explicit-kv-candidate-c-v1",
        "seed": seed,
        "read_mode": mode,
        "trainable_parameters": model.count_parameters(),
        "steps": steps,
        "learning_rate": learning_rate,
        "train_examples": len(train),
        "ood_examples": len(ood),
        "train_maps": len({x.metadata["map_id"] for x in train}),
        "ood_maps": len({x.metadata["map_id"] for x in ood}),
        "first_loss": first_loss,
        "final_loss": final_loss,
        "train": train_metrics,
        "ood": ood_metrics,
        "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
        "elapsed_seconds": time.perf_counter() - started,
        "parameter_manifest": model.parameter_manifest(),
        "warning": "Synthetic explicit-KV benchmark; not evidence of general intelligence.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{mode}-seed-{seed}"
    torch.save({"model": model.state_dict(), "seed": seed, "read_mode": mode},
               output_dir / f"{stem}.pt")
    (output_dir / f"{stem}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--modes", nargs="+", choices=[
        "learned", "disabled", "shuffled_values", "random_read", "position_only", "no_write"
    ], default=["learned", "disabled", "shuffled_values", "random_read", "position_only"])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/explicit-kv-candidate-c"))
    args = parser.parse_args()
    if not args.seeds or not args.modes or min(args.steps, args.learning_rate) <= 0:
        raise SystemExit("seeds, modes, steps, and learning rate must be positive")
    train, ood = build_explicit_kv_splits(20261211, (2, 4), 8, 4)
    reports = [
        run_cell(seed, mode, args.steps, args.learning_rate, args.output_dir, train, ood)
        for mode in args.modes for seed in args.seeds
    ]
    summary = {
        "protocol": "explicit-kv-candidate-c-v1",
        "cell_count": len(reports),
        "fit_gate_passed_cells": sum(r["train_fit_gate_passed"] for r in reports),
        "modes": {
            mode: {
                "cells": len(rows),
                "train_exact_mean": statistics.fmean(r["train"]["exact_match"] for r in rows),
                "ood_exact_mean": statistics.fmean(r["ood"]["exact_match"] for r in rows),
                "ood_map_macro_mean": statistics.fmean(r["ood"]["map_macro_exact"] for r in rows),
                "fit_gate_passed_cells": sum(r["train_fit_gate_passed"] for r in rows),
                "mean_seconds": statistics.fmean(r["elapsed_seconds"] for r in rows),
            }
            for mode in args.modes
            for rows in [[r for r in reports if r["read_mode"] == mode]]
        },
        "reports": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "cell_count": summary["cell_count"],
        "fit_gate_passed_cells": summary["fit_gate_passed_cells"],
        "modes": summary["modes"],
    }), flush=True)


if __name__ == "__main__":
    main()
