"""Train and audit Candidate C v5.1 randomized schedule memory."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.explicit_kv_memory_overwrite import ExplicitKVOverwriteMemoryModel
from agi_ai.explicit_kv_overwrite_v5_1_retrieval import (
    build_explicit_kv_overwrite_v5_1_splits,
)

WRITE_RE = re.compile(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>")
QUERY_RE = re.compile(r"<QUERY>(.)<ANSWER>$")
CONTROL_MODES = (
    "learned", "latest_slot", "first_slot", "permuted_values",
    "query_modulo_slot", "disabled", "no_write",
)


def parse_row(example):
    writes = WRITE_RE.findall(example.prompt)
    query = QUERY_RE.search(example.prompt)
    if query is None or not writes:
        raise ValueError("malformed v5.1 prompt")
    return {
        "writes": writes,
        "query": query.group(1),
        "target": example.target,
        "metadata": example.metadata,
    }


def grouped_rows(examples):
    groups = defaultdict(list)
    for example in examples:
        groups[example.metadata["map_id"]].append(parse_row(example))
    return [groups[key] for key in sorted(groups)]


def run_group(model, rows, device, read_mode="learned", permutation_seed=0):
    batch = len(rows)
    writes = rows[0]["writes"]
    if any(row["writes"] != writes for row in rows):
        raise ValueError("all rows in a map group must share the same write history")
    memory = model.empty_memory(batch, device)
    for key, value in writes:
        key_ids = torch.full((batch, 1), ord(key), dtype=torch.long, device=device)
        value_ids = torch.full((batch, 1), ord(value), dtype=torch.long, device=device)
        memory = model.write(memory, key_ids, value_ids)
    queries = torch.tensor(
        [[ord(row["query"])] for row in rows], dtype=torch.long, device=device
    )
    targets = torch.tensor(
        [ord(row["target"]) for row in rows], dtype=torch.long, device=device
    )
    if read_mode == "no_write":
        memory = model.empty_memory(batch, device)
    if read_mode == "permuted_values":
        torch.manual_seed(permutation_seed)
    model_mode = {
        "first_slot": "position_only",
        "query_modulo_slot": "random_read",
    }.get(read_mode, read_mode)
    logits, weights = model.read(memory, queries, read_mode=model_mode)
    loss_sum = F.cross_entropy(logits, targets, reduction="sum")
    correct = int((logits.argmax(dim=-1) == targets).sum().item())
    return loss_sum, correct, len(rows), weights


def evaluate(model, examples, device, read_mode, permutation_seed):
    model.eval()
    total_loss = total_correct = total = 0.0
    by_query_type = defaultdict(lambda: [0, 0])
    by_fact_count = defaultdict(lambda: [0, 0])
    by_signature = defaultdict(lambda: [0, 0])
    by_updated_key_count = defaultdict(lambda: [0, 0])
    by_target_position = defaultdict(lambda: [0, 0])
    by_updated_target_position = defaultdict(lambda: [0, 0])
    per_map = {}
    update_target_position_exposure = defaultdict(int)
    update_event_position_exposure = defaultdict(int)
    with torch.no_grad():
        for group_index, rows in enumerate(grouped_rows(examples)):
            loss_sum, correct, count, _ = run_group(
                model, rows, device, read_mode, permutation_seed + group_index
            )
            total_loss += float(loss_sum)
            total_correct += correct
            total += count
            first = rows[0]["metadata"]
            per_map[first["map_id"]] = {"correct": correct, "total": count}
            for position in json.loads(first["updated_key_positions"]):
                update_target_position_exposure[str(position)] += 1
            for position in json.loads(first["update_event_positions"]):
                update_event_position_exposure[str(position)] += 1
            for row in rows:
                meta = row["metadata"]
                _, row_correct, _, _ = run_group(
                    model, [row], device, read_mode, permutation_seed + group_index
                )
                for table, key in (
                    (by_query_type, meta["query_type"]),
                    (by_fact_count, meta["fact_count"]),
                    (by_signature, meta["schedule_signature"]),
                    (by_updated_key_count, meta["distinct_updated_key_count"]),
                    (by_target_position, meta["query_insertion_index"]),
                ):
                    table[key][0] += row_correct
                    table[key][1] += 1
                if meta["query_type"] == "updated_key":
                    key = meta["query_insertion_index"]
                    by_updated_target_position[key][0] += row_correct
                    by_updated_target_position[key][1] += 1

    def serialize(table):
        return {
            str(key): {
                "correct": good,
                "total": count,
                "exact_match": good / count if count else 0.0,
            }
            for key, (good, count) in sorted(table.items())
        }

    map_scores = [
        value["correct"] / value["total"] for value in per_map.values()
    ]
    return {
        "loss": total_loss / total if total else 0.0,
        "correct": int(total_correct),
        "total": int(total),
        "exact_match": total_correct / total if total else 0.0,
        "map_macro_exact": statistics.fmean(map_scores) if map_scores else 0.0,
        "map_count": len(per_map),
        "by_query_type": serialize(by_query_type),
        "by_fact_count": serialize(by_fact_count),
        "by_schedule_signature": serialize(by_signature),
        "by_distinct_updated_key_count": serialize(by_updated_key_count),
        "by_target_insertion_position": serialize(by_target_position),
        "by_updated_target_insertion_position": serialize(by_updated_target_position),
        "update_target_position_exposure": dict(sorted(update_target_position_exposure.items())),
        "update_event_position_exposure": dict(sorted(update_event_position_exposure.items())),
        "per_map": per_map,
    }


def train_one(model_seed, dataset_seed, args):
    random.seed(model_seed)
    torch.manual_seed(model_seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    train, ood = build_explicit_kv_overwrite_v5_1_splits(
        dataset_seed,
        fact_counts=tuple(args.fact_counts),
        signatures_per_cell=args.signatures_per_cell,
        replicas_per_signature=args.replicas_per_signature,
    )
    train_groups = grouped_rows(train)
    model = ExplicitKVOverwriteMemoryModel(read_mode="learned").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    exposures = defaultdict(int)
    started = time.perf_counter()
    first_group_equal_loss = final_group_equal_loss = 0.0
    first_weighted_loss = final_weighted_loss = 0.0

    for step in range(args.steps):
        model.train()
        group_losses = []
        weighted_loss_sum = 0.0
        query_count = 0
        for rows in train_groups:
            loss_sum, _, count, _ = run_group(model, rows, device)
            group_losses.append(loss_sum / count)
            weighted_loss_sum += float(loss_sum.detach())
            query_count += count
            meta = rows[0]["metadata"]
            exposures[f"facts={meta['fact_count']}"] += count
            exposures[f"signature={meta['schedule_hash']}"] += count
        group_equal = torch.stack(group_losses).mean()
        query_weighted = weighted_loss_sum / query_count
        optimizer.zero_grad(set_to_none=True)
        group_equal.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 0:
            first_group_equal_loss = float(group_equal.detach())
            first_weighted_loss = query_weighted
        final_group_equal_loss = float(group_equal.detach())
        final_weighted_loss = query_weighted

    train_metrics = evaluate(model, train, device, "learned", model_seed)
    controls = {
        mode: evaluate(model, ood, device, mode, model_seed + 100_000)
        for mode in CONTROL_MODES
    }
    train_sigs = {x.metadata["schedule_signature"] for x in train}
    ood_sigs = {x.metadata["schedule_signature"] for x in ood}
    train_maps = {x.metadata["map_hash"] for x in train}
    ood_maps = {x.metadata["map_hash"] for x in ood}
    train_histories = {x.metadata["history_hash"] for x in train}
    ood_histories = {x.metadata["history_hash"] for x in ood}
    if model.count_parameters() != 129_600:
        raise RuntimeError("Candidate C parameter budget changed")
    if train_sigs & ood_sigs or train_maps & ood_maps or train_histories & ood_histories:
        raise RuntimeError("train/OOD structural or data hashes overlap")
    for metrics in [train_metrics, *controls.values()]:
        for field in ("loss", "exact_match", "map_macro_exact"):
            if not math.isfinite(metrics[field]):
                raise RuntimeError(f"non-finite metric: {field}")
    if any(metrics["total"] != len(ood) for metrics in controls.values()):
        raise RuntimeError("control denominators do not match OOD query count")
    learned_by_map = controls["learned"]["per_map"]
    latest_by_map = controls["latest_slot"]["per_map"]
    paired_map_deltas = {
        map_id: (
            learned_by_map[map_id]["correct"] / learned_by_map[map_id]["total"]
            - latest_by_map[map_id]["correct"] / latest_by_map[map_id]["total"]
        )
        for map_id in learned_by_map
    }
    paired_micro_delta = (
        controls["learned"]["correct"] - controls["latest_slot"]["correct"]
    ) / len(ood)
    report = {
        "protocol": "explicit-kv-overwrite-v5.1",
        "model_seed": model_seed,
        "dataset_seed": dataset_seed,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "trainable_parameters": model.count_parameters(),
        "parameter_manifest": model.parameter_manifest(),
        "train_examples": len(train),
        "ood_examples": len(ood),
        "train_maps": len({x.metadata["map_id"] for x in train}),
        "ood_maps": len({x.metadata["map_id"] for x in ood}),
        "train_schedule_signature_count": len(train_sigs),
        "ood_schedule_signature_count": len(ood_sigs),
        "schedule_signature_intersection_count": len(train_sigs & ood_sigs),
        "train_map_hashes": sorted(train_maps),
        "ood_map_hashes": sorted(ood_maps),
        "train_history_hashes": sorted(train_histories),
        "ood_history_hashes": sorted(ood_histories),
        "first_group_equal_loss": first_group_equal_loss,
        "final_group_equal_loss": final_group_equal_loss,
        "first_query_weighted_loss": first_weighted_loss,
        "final_query_weighted_loss": final_weighted_loss,
        "train": train_metrics,
        "ood_controls": controls,
        "paired_learned_minus_latest_slot": {
            "micro_exact_match_delta": paired_micro_delta,
            "map_macro_exact_match_delta": statistics.fmean(paired_map_deltas.values()),
            "maps_learned_win": sum(value > 0 for value in paired_map_deltas.values()),
            "maps_tie": sum(value == 0 for value in paired_map_deltas.values()),
            "maps_latest_slot_win": sum(value < 0 for value in paired_map_deltas.values()),
        },
        "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
        "optimizer_query_exposures": dict(sorted(exposures.items())),
        "elapsed_seconds": time.perf_counter() - started,
        "warning": (
            "Synthetic byte-symbol benchmark only. Overwrite slot matching "
            "uses exact tensor equality; it is not learned write addressing."
        ),
    }
    return report, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 71, 101, 113, 127, 149, 173, 197])
    parser.add_argument("--dataset-seeds", nargs="+", type=int, default=[20261214, 20261215, 20261216])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--fact-counts", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--signatures-per-cell", type=int, default=8)
    parser.add_argument("--replicas-per-signature", type=int, default=1)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/explicit-kv-overwrite-v5-1"),
    )
    args = parser.parse_args()
    if not args.seeds or not args.dataset_seeds or args.steps < 1:
        raise SystemExit("seeds, dataset seeds, and steps must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for dataset_seed in args.dataset_seeds:
        for model_seed in args.seeds:
            report, model = train_one(model_seed, dataset_seed, args)
            stem = f"model-{model_seed}-data-{dataset_seed}"
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_seed": model_seed,
                    "dataset_seed": dataset_seed,
                    "read_mode": "learned",
                },
                args.output_dir / f"{stem}.pt",
            )
            (args.output_dir / f"{stem}.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            reports.append(report)
    summary = {
        "protocol": "explicit-kv-overwrite-v5.1",
        "run_count": len(reports),
        "fit_gate_passed_runs": sum(x["train_fit_gate_passed"] for x in reports),
        "ood_learned_micro_mean": statistics.fmean(
            x["ood_controls"]["learned"]["exact_match"] for x in reports
        ),
        "ood_latest_slot_micro_mean": statistics.fmean(
            x["ood_controls"]["latest_slot"]["exact_match"] for x in reports
        ),
        "ood_learned_map_macro_mean": statistics.fmean(
            x["ood_controls"]["learned"]["map_macro_exact"] for x in reports
        ),
        "ood_latest_slot_map_macro_mean": statistics.fmean(
            x["ood_controls"]["latest_slot"]["map_macro_exact"] for x in reports
        ),
        "reports": reports,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "run_count": summary["run_count"],
        "fit_gate_passed_runs": summary["fit_gate_passed_runs"],
        "ood_learned_micro_mean": summary["ood_learned_micro_mean"],
        "ood_latest_slot_micro_mean": summary["ood_latest_slot_micro_mean"],
    }), flush=True)


if __name__ == "__main__":
    main()
