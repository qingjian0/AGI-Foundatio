"""Train Candidate C with repeated-key latest-write-wins memory updates."""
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

from agi_ai.explicit_kv_memory_overwrite import ExplicitKVOverwriteMemoryModel
from agi_ai.explicit_kv_overwrite_retrieval import build_explicit_kv_overwrite_splits
from agi_ai.explicit_kv_retrieval import KEYS, VALUES

FACT_RE = re.compile(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>")
QUERY_RE = re.compile(r"<QUERY>(.)<ANSWER>$")
CONTROL_MODES = ("learned", "shuffled_values", "disabled", "random_read", "position_only", "no_write")


def parse_example(example):
    facts = FACT_RE.findall(example.prompt)
    query = QUERY_RE.search(example.prompt)
    if query is None or not facts:
        raise ValueError("malformed explicit KV example")
    return (
        facts,
        query.group(1),
        example.target,
        example.metadata["map_id"],
        len(facts),
        int(example.metadata["unique_fact_count"]),
        query.group(1) == example.metadata["overwritten_key"],
    )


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
        groups[row[4]].append(row)
    return [groups[n] for n in sorted(groups)]


def run_group(model, rows, device, read_mode="learned"):
    keys, values, queries, targets = encode_batch(rows, device)
    memory = model.empty_memory(len(rows), device)
    for slot in range(keys.shape[1]):
        memory = model.write(memory, keys[:, slot, :], values[:, slot, :])
    if read_mode == "no_write":
        memory = model.empty_memory(len(rows), device)
    logits, weights = model.read(memory, queries, read_mode=read_mode)
    return F.cross_entropy(logits, targets), logits.argmax(dim=-1), targets, weights


def evaluate(model, examples, device, read_mode="learned"):
    model.eval()
    total = correct = 0
    by_map = defaultdict(lambda: [0, 0])
    by_count = defaultdict(lambda: [0, 0])
    by_query_type = defaultdict(lambda: [0, 0])
    with torch.no_grad():
        for rows in grouped_rows(examples):
            _, predictions, targets, _ = run_group(model, rows, device, read_mode)
            for row, prediction, target in zip(rows, predictions.tolist(), targets.tolist()):
                ok = int(prediction == target)
                correct += ok
                total += 1
                by_map[row[3]][0] += ok
                by_map[row[3]][1] += 1
                by_count[row[5]][0] += ok
                by_count[row[5]][1] += 1
                query_type = "overwritten_key" if row[6] else "unmodified_key"
                by_query_type[query_type][0] += ok
                by_query_type[query_type][1] += 1
    map_scores = [good / count for good, count in by_map.values()]
    return {
        "exact_match": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "map_macro_exact": statistics.fmean(map_scores) if map_scores else 0.0,
        "map_count": len(by_map),
        "by_query_type": {
            name: {
                "correct": good,
                "total": count,
                "exact_match": good / count,
            }
            for name, (good, count) in sorted(by_query_type.items())
        },
        "by_fact_count": {
            str(n): {"correct": good, "total": count, "exact_match": good / count}
            for n, (good, count) in sorted(by_count.items())
        },
        "per_map": {
            key: {"correct": good, "total": count, "exact_match": good / count}
            for key, (good, count) in sorted(by_map.items())
        },
    }


def run_seed(seed, steps, learning_rate, output_dir, train, ood, dataset_seed):
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = ExplicitKVOverwriteMemoryModel(read_mode="learned").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    groups = grouped_rows(train)
    started = time.perf_counter()
    model.train()
    first_loss = final_loss = None
    for step in range(1, steps + 1):
        losses = [run_group(model, rows, device, "learned")[0] for rows in groups]
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        first_loss = float(loss.detach()) if first_loss is None else first_loss
        final_loss = float(loss.detach())
    train_metrics = evaluate(model, train, device, "learned")
    controls = {
        mode: evaluate(model, ood, device, mode)
        for mode in CONTROL_MODES
    }
    report = {
        "protocol": "explicit-kv-overwrite-v4",
        "seed": seed,
        "trainable_parameters": model.count_parameters(),
        "steps": steps,
        "learning_rate": learning_rate,
        "train_examples": len(train),
        "ood_examples": len(ood),
        "train_unique_fact_counts": sorted({int(x.metadata["unique_fact_count"]) for x in train}),
        "ood_unique_fact_counts": sorted({int(x.metadata["unique_fact_count"]) for x in ood}),
        "dataset_seed": dataset_seed,
        "overwrite_updates_per_map": 2,
        "key_alphabet": KEYS,
        "value_alphabet": VALUES,
        "train_map_hashes": sorted({x.metadata["map_hash"] for x in train}),
        "ood_map_hashes": sorted({x.metadata["map_hash"] for x in ood}),
        "train_maps": len({x.metadata["map_id"] for x in train}),
        "ood_maps": len({x.metadata["map_id"] for x in ood}),
        "first_loss": first_loss,
        "final_loss": final_loss,
        "train": train_metrics,
        "inference_controls": controls,
        "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
        "elapsed_seconds": time.perf_counter() - started,
        "parameter_manifest": model.parameter_manifest(),
        "warning": "Synthetic explicit-KV benchmark; not evidence of general intelligence.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"learned-seed-{seed}"
    torch.save({"model": model.state_dict(), "seed": seed, "read_mode": "learned"},
               output_dir / f"{stem}.pt")
    (output_dir / f"{stem}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 71, 101, 113, 127, 149, 173, 197])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dataset-seed", type=int, default=20261213)
    parser.add_argument("--ood-fact-counts", nargs="+", type=int, default=[2, 4, 8, 16, 32])
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/explicit-kv-overwrite-v4"))
    args = parser.parse_args()
    if not args.seeds or args.steps < 1 or args.learning_rate <= 0:
        raise SystemExit("seeds, steps, and learning rate must be positive")
    train, ood = build_explicit_kv_overwrite_splits(
        args.dataset_seed,
        train_fact_counts=(2, 4, 8),
        train_maps_per_length=8,
        ood_maps_per_length=4,
        ood_fact_counts=tuple(args.ood_fact_counts),
    )
    reports = [
        run_seed(seed, args.steps, args.learning_rate, args.output_dir, train, ood, args.dataset_seed)
        for seed in args.seeds
    ]
    modes = CONTROL_MODES
    summary = {
        "protocol": "explicit-kv-overwrite-v4",
        "dataset_seed": args.dataset_seed,
        "overwrite_updates_per_map": 2,
        "cell_count": len(reports),
        "fit_gate_passed_cells": sum(r["train_fit_gate_passed"] for r in reports),
        "train_exact_mean": statistics.fmean(r["train"]["exact_match"] for r in reports),
        "query_type_ood_exact_mean": {
            query_type: statistics.fmean(
                report["inference_controls"]["learned"]["by_query_type"][query_type]["exact_match"]
                for report in reports
            )
            for query_type in ("overwritten_key", "unmodified_key")
        },
        "inference_controls": {
            mode: {
                "ood_exact_mean": statistics.fmean(
                    r["inference_controls"][mode]["exact_match"] for r in reports
                ),
                "ood_map_macro_mean": statistics.fmean(
                    r["inference_controls"][mode]["map_macro_exact"] for r in reports
                ),
                "by_fact_count": {
                    str(count): statistics.fmean(
                        r["inference_controls"][mode]["by_fact_count"][str(count)]["exact_match"]
                        for r in reports
                    )
                    for count in args.ood_fact_counts
                },
            } for mode in modes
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
        "train_exact_mean": summary["train_exact_mean"],
        "inference_controls": summary["inference_controls"],
    }), flush=True)


if __name__ == "__main__":
    main()
