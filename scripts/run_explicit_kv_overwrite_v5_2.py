"""Train and audit Candidate C v5.2 on compositional two-byte keys."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.explicit_kv_memory_overwrite import ExplicitKVOverwriteMemoryModel
from agi_ai.explicit_kv_overwrite_v5_2_retrieval import (
    build_explicit_kv_overwrite_v5_2_splits,
    parse_v5_2_prompt,
)

CONTROL_MODES = (
    "learned",
    "latest_slot",
    "first_slot",
    "shuffled_values",
    "permuted_values",
    "query_modulo_slot",
    "disabled",
    "no_write",
)


def parse_row(example):
    writes, query = parse_v5_2_prompt(example.prompt)
    return {
        "writes": writes,
        "query": query,
        "target": ord(example.target),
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
        raise ValueError("all rows in a map group must share one write history")
    memory = model.empty_memory(batch, device)
    for key, value in writes:
        key_ids = torch.tensor(
            [list(key)] * batch, dtype=torch.long, device=device
        )
        value_ids = torch.full(
            (batch, 1), value, dtype=torch.long, device=device
        )
        memory = model.write(memory, key_ids, value_ids)

    queries = torch.tensor(
        [list(row["query"]) for row in rows], dtype=torch.long, device=device
    )
    targets = torch.tensor(
        [row["target"] for row in rows], dtype=torch.long, device=device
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
    predictions = logits.argmax(dim=-1)
    correct = predictions.eq(targets)
    return loss_sum, correct, len(rows), weights


def evaluate(model, examples, device, read_mode, permutation_seed):
    model.eval()
    total_loss = 0.0
    total_correct = total = 0
    by_query_type = defaultdict(lambda: [0, 0])
    by_fact_count = defaultdict(lambda: [0, 0])
    per_map = {}
    map_scores_by_fact_count = defaultdict(list)
    with torch.no_grad():
        for group_index, rows in enumerate(grouped_rows(examples)):
            loss_sum, correct_mask, count, _ = run_group(
                model, rows, device, read_mode, permutation_seed + group_index
            )
            correct_values = correct_mask.to(torch.int64).tolist()
            total_loss += float(loss_sum)
            total_correct += sum(correct_values)
            total += count
            first = rows[0]["metadata"]
            map_correct = sum(correct_values)
            fact_count = int(first["fact_count"])
            map_id = first["map_id"]
            map_score = map_correct / count
            per_map[map_id] = {
                "fact_count": fact_count,
                "correct": map_correct,
                "total": count,
                "exact_match": map_score,
            }
            map_scores_by_fact_count[str(fact_count)].append(map_score)
            for row, is_correct in zip(rows, correct_values, strict=True):
                meta = row["metadata"]
                by_query_type[meta["query_type"]][0] += is_correct
                by_query_type[meta["query_type"]][1] += 1
                by_fact_count[meta["fact_count"]][0] += is_correct
                by_fact_count[meta["fact_count"]][1] += 1

    def serialize(table):
        return {
            str(key): {
                "correct": good,
                "total": count,
                "exact_match": good / count if count else 0.0,
            }
            for key, (good, count) in sorted(table.items())
        }

    return {
        "loss": total_loss / total if total else 0.0,
        "correct": int(total_correct),
        "total": int(total),
        "exact_match": total_correct / total if total else 0.0,
        "map_macro_exact": (
            statistics.fmean(item["exact_match"] for item in per_map.values())
            if per_map else 0.0
        ),
        "map_count": len(per_map),
        "by_query_type": serialize(by_query_type),
        "by_fact_count": serialize(by_fact_count),
        "by_fact_count_map_macro_exact": {
            key: statistics.fmean(scores)
            for key, scores in sorted(map_scores_by_fact_count.items())
        },
        "per_map": per_map,
    }


def _pair_set(examples):
    pairs = set()
    for example in examples:
        pairs.update(json.loads(example.metadata["map_key_pairs"]))
    return pairs

def _pair_component_coverage(pairs):
    decoded = [bytes.fromhex(pair) for pair in pairs]
    return {
        "first_byte": sorted({pair[0] for pair in decoded}),
        "second_byte": sorted({pair[1] for pair in decoded}),
    }


def _paired_delta(learned, control):
    learned_maps = learned["per_map"]
    control_maps = control["per_map"]
    if set(learned_maps) != set(control_maps):
        raise RuntimeError("paired controls do not contain identical map IDs")
    deltas = [
        learned_maps[map_id]["exact_match"] - control_maps[map_id]["exact_match"]
        for map_id in learned_maps
    ]
    return {
        "micro_exact_match_delta": (
            learned["correct"] - control["correct"]
        ) / learned["total"],
        "map_macro_exact_match_delta": statistics.fmean(deltas),
        "maps_learned_win": sum(value > 0 for value in deltas),
        "maps_tie": sum(value == 0 for value in deltas),
        "maps_control_win": sum(value < 0 for value in deltas),
    }


def train_one(model_seed, dataset_seed, args):
    random.seed(model_seed)
    torch.manual_seed(model_seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    train, ood = build_explicit_kv_overwrite_v5_2_splits(
        dataset_seed,
        fact_counts=tuple(args.fact_counts),
        signatures_per_cell=args.signatures_per_cell,
        replicas_per_signature=args.replicas_per_signature,
    )
    train_groups = grouped_rows(train)
    model = ExplicitKVOverwriteMemoryModel(read_mode="learned").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    started = time.perf_counter()
    first_loss = final_loss = 0.0
    query_exposures = defaultdict(int)

    for step in range(args.steps):
        model.train()
        group_losses = []
        for rows in train_groups:
            loss_sum, _, count, _ = run_group(model, rows, device)
            group_losses.append(loss_sum / count)
            meta = rows[0]["metadata"]
            query_exposures[f"facts={meta['fact_count']}"] += count
            query_exposures[f"signature={meta['schedule_hash']}"] += count
        objective = torch.stack(group_losses).mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 0:
            first_loss = float(objective.detach())
        final_loss = float(objective.detach())

    train_metrics = evaluate(model, train, device, "learned", model_seed)
    controls = {
        mode: evaluate(model, ood, device, mode, model_seed + 100_000)
        for mode in CONTROL_MODES
    }
    train_pairs = _pair_set(train)
    ood_pairs = _pair_set(ood)
    train_signatures = {row.metadata["schedule_signature"] for row in train}
    ood_signatures = {row.metadata["schedule_signature"] for row in ood}
    train_maps = {row.metadata["map_hash"] for row in train}
    ood_maps = {row.metadata["map_hash"] for row in ood}
    train_histories = {row.metadata["history_hash"] for row in train}
    ood_histories = {row.metadata["history_hash"] for row in ood}
    if model.count_parameters() != 129_600:
        raise RuntimeError("Candidate C parameter budget changed")
    if train_pairs & ood_pairs:
        raise RuntimeError("train/OOD complete key-pair overlap")
    if train_signatures & ood_signatures:
        raise RuntimeError("train/OOD schedule signatures overlap")
    if train_maps & ood_maps or train_histories & ood_histories:
        raise RuntimeError("train/OOD map or write-history hashes overlap")
    if any(metrics["total"] != len(ood) for metrics in controls.values()):
        raise RuntimeError("control denominators do not match OOD query count")
    for metrics in [train_metrics, *controls.values()]:
        for field in ("loss", "exact_match", "map_macro_exact"):
            if not math.isfinite(metrics[field]):
                raise RuntimeError(f"non-finite metric: {field}")

    pair_components_train = sorted(
        {int(pair[position:position + 2], 16)
         for pair in train_pairs for position in (0, 2)}
    )
    pair_components_ood = sorted(
        {int(pair[position:position + 2], 16)
         for pair in ood_pairs for position in (0, 2)}
    )
    learned = controls["learned"]
    paired_controls = {
        mode: _paired_delta(learned, controls[mode])
        for mode in ("shuffled_values", "latest_slot", "permuted_values")
    }
    report = {
        "protocol": "explicit-kv-overwrite-v5.2-compositional-keys",
        "model_seed": model_seed,
        "dataset_seed": dataset_seed,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "trainable_parameters": model.count_parameters(),
        "parameter_manifest": model.parameter_manifest(),
        "train_examples": len(train),
        "ood_examples": len(ood),
        "train_maps": len({row.metadata["map_id"] for row in train}),
        "ood_maps": len({row.metadata["map_id"] for row in ood}),
        "train_schedule_signature_count": len(train_signatures),
        "ood_schedule_signature_count": len(ood_signatures),
        "schedule_signature_intersection_count": len(
            train_signatures & ood_signatures
        ),
        "train_pair_count": len(train_pairs),
        "ood_pair_count": len(ood_pairs),
        "train_ood_pair_intersection_count": len(train_pairs & ood_pairs),
        "train_component_values": pair_components_train,
        "ood_component_values": pair_components_ood,
        "train_component_values_by_position": _pair_component_coverage(train_pairs),
        "ood_component_values_by_position": _pair_component_coverage(ood_pairs),
        "train_map_hashes": sorted(train_maps),
        "ood_map_hashes": sorted(ood_maps),
        "train_history_hashes": sorted(train_histories),
        "ood_history_hashes": sorted(ood_histories),
        "first_train_loss": first_loss,
        "final_train_loss": final_loss,
        "train": train_metrics,
        "ood_controls": controls,
        "paired_learned_minus_controls": paired_controls,
        "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
        "optimizer_query_exposures": dict(sorted(query_exposures.items())),
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation_limit": (
            "Synthetic two-byte compositional-key associative retrieval only. "
            "Write-slot replacement still uses exact equality of encoded key vectors."
        ),
    }
    return report, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", nargs="+", type=int,
        default=[17, 29, 43, 71, 101, 113, 127, 149, 173, 197],
    )
    parser.add_argument(
        "--dataset-seeds", nargs="+", type=int,
        default=[20261221, 20261222, 20261223],
    )
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--fact-counts", nargs="+", type=int, default=[4, 8, 16, 32, 64]
    )
    parser.add_argument("--signatures-per-cell", type=int, default=4)
    parser.add_argument("--replicas-per-signature", type=int, default=1)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/explicit-kv-overwrite-v5-2"),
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
        "protocol": "explicit-kv-overwrite-v5.2-compositional-keys",
        "run_count": len(reports),
        "fit_gate_passed_runs": sum(
            report["train_fit_gate_passed"] for report in reports
        ),
        "reports": reports,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "run_count": summary["run_count"],
        "fit_gate_passed_runs": summary["fit_gate_passed_runs"],
        "mean_ood_learned_exact": statistics.fmean(
            report["ood_controls"]["learned"]["exact_match"]
            for report in reports
        ),
    }), flush=True)


if __name__ == "__main__":
    main()
