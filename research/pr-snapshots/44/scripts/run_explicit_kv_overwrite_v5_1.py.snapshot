"""Train Candidate C on interleaved multi-key latest-write-wins histories."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.explicit_kv_memory_overwrite import ExplicitKVOverwriteMemoryModel
from agi_ai.explicit_kv_overwrite_v5_1_retrieval import (
    build_explicit_kv_overwrite_v5_1_splits,
)
from agi_ai.explicit_kv_retrieval import KEYS, VALUES

FACT_RE = re.compile(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>")
QUERY_RE = re.compile(r"<QUERY>(.)<ANSWER>$")
CONTROL_MODES = (
    "learned",
    "shuffled_values",
    "disabled",
    "query_modulo_slot",
    "first_slot",
    "latest_slot",
    "no_write",
)


def parse_example(example):
    facts = FACT_RE.findall(example.prompt)
    query = QUERY_RE.search(example.prompt)
    if query is None or not facts:
        raise ValueError("malformed Candidate C v5.1 example")
    metadata = example.metadata
    return (
        facts,
        query.group(1),
        example.target,
        metadata["map_id"],
        len(facts),
        int(metadata["unique_fact_count"]),
        metadata["write_pattern"],
        metadata["update_profile"],
        int(metadata["update_event_count"]),
        int(metadata["distinct_updated_key_count"]),
        metadata["query_type"],
        metadata["history_hash"],
        metadata["schedule_signature"],
        int(metadata["query_key_position"]),
        metadata["updated_key_positions"],
    )


def grouped_rows(examples):
    groups = defaultdict(list)
    for example in examples:
        row = parse_example(example)
        groups[(row[5], row[6])].append(row)
    return [groups[key] for key in sorted(groups)]


def encode_batch(rows, device):
    facts = [row[0] for row in rows]
    queries = torch.tensor(
        [[ord(row[1])] for row in rows], dtype=torch.long, device=device
    )
    targets = torch.tensor(
        [ord(row[2]) for row in rows], dtype=torch.long, device=device
    )
    keys = torch.tensor(
        [[[ord(key)] for key, _ in mapping] for mapping in facts],
        dtype=torch.long,
        device=device,
    )
    values = torch.tensor(
        [[[ord(value)] for _, value in mapping] for mapping in facts],
        dtype=torch.long,
        device=device,
    )
    return keys, values, queries, targets


def _value_permutation(map_id: str, slots: int) -> list[int]:
    seed = int(hashlib.sha256(map_id.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    permutation = list(range(slots))
    rng.shuffle(permutation)
    if slots > 1 and permutation == list(range(slots)):
        permutation = permutation[1:] + permutation[:1]
    return permutation


def run_group(model, rows, device, read_mode="learned"):
    keys, values, queries, targets = encode_batch(rows, device)
    memory = model.empty_memory(len(rows), device)
    for event_index in range(keys.shape[1]):
        memory = model.write(
            memory, keys[:, event_index, :], values[:, event_index, :]
        )
    value_permutations = {}
    effective_mode = read_mode
    if read_mode == "shuffled_values" and memory.shape[1] > 1:
        memory = memory.clone()
        for row_index, row in enumerate(rows):
            permutation = _value_permutation(row[3], memory.shape[1])
            memory[row_index, :, 1, :] = memory[row_index, permutation, 1, :]
            value_permutations[row[3]] = permutation
        effective_mode = "learned"
    if read_mode == "no_write":
        memory = model.empty_memory(len(rows), device)
    logits, weights = model.read(memory, queries, read_mode=effective_mode)
    return (
        F.cross_entropy(logits, targets),
        logits.argmax(dim=-1),
        targets,
        weights,
        value_permutations,
    )


def evaluate(model, examples, device, read_mode="learned"):
    model.eval()
    total = correct = 0
    by_map = defaultdict(lambda: [0, 0])
    by_count = defaultdict(lambda: [0, 0])
    by_query_type = defaultdict(lambda: [0, 0])
    by_profile = defaultdict(lambda: [0, 0])
    by_update_count = defaultdict(lambda: [0, 0])
    by_updated_key_count = defaultdict(lambda: [0, 0])
    by_schedule_signature = defaultdict(lambda: [0, 0])
    by_query_position = defaultdict(lambda: [0, 0])
    update_positions_by_map = {}
    value_permutations = {}
    with torch.no_grad():
        for rows in grouped_rows(examples):
            _, predictions, targets, _, permutations = run_group(
                model, rows, device, read_mode
            )
            value_permutations.update(permutations)
            for row, prediction, target in zip(
                rows, predictions.tolist(), targets.tolist()
            ):
                ok = int(prediction == target)
                correct += ok
                total += 1
                by_map[row[3]][0] += ok
                by_map[row[3]][1] += 1
                by_count[row[5]][0] += ok
                by_count[row[5]][1] += 1
                by_profile[row[7]][0] += ok
                by_profile[row[7]][1] += 1
                by_update_count[row[8]][0] += ok
                by_update_count[row[8]][1] += 1
                by_updated_key_count[row[9]][0] += ok
                by_updated_key_count[row[9]][1] += 1
                by_schedule_signature[row[12]][0] += ok
                by_schedule_signature[row[12]][1] += 1
                by_query_type[row[10]][0] += ok
                by_query_type[row[10]][1] += 1
                by_query_position[row[13]][0] += ok
                by_query_position[row[13]][1] += 1
                update_positions_by_map[row[3]] = json.loads(row[14])

    def serialize(groups):
        return {
            str(key): {
                "correct": good,
                "total": count,
                "exact_match": good / count,
            }
            for key, (good, count) in sorted(groups.items())
        }

    map_scores = [good / count for good, count in by_map.values()]
    update_target_position_counts = Counter(
        position
        for positions in update_positions_by_map.values()
        for position in positions
    )
    return {
        "exact_match": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "map_macro_exact": statistics.fmean(map_scores) if map_scores else 0.0,
        "map_count": len(by_map),
        "by_query_type": serialize(by_query_type),
        "by_fact_count": serialize(by_count),
        "by_update_profile": serialize(by_profile),
        "by_update_event_count": serialize(by_update_count),
        "by_distinct_updated_key_count": serialize(by_updated_key_count),
        "by_schedule_signature": serialize(by_schedule_signature),
        "by_query_position": serialize(by_query_position),
        "update_target_position_counts": dict(sorted(update_target_position_counts.items())),
        "value_permutations": value_permutations,
        "per_map": serialize(by_map),
    }


def run_seed(
    seed, steps, learning_rate, output_dir, train, ood, dataset_seed
):
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = ExplicitKVOverwriteMemoryModel(read_mode="learned").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    groups = grouped_rows(train)
    group_sizes = [len(rows) for rows in groups]
    group_size_tensor = torch.tensor(group_sizes, dtype=torch.float32, device=device)
    group_sample_counts = [
        {
            "fact_count": rows[0][5],
            "write_pattern": rows[0][6],
            "examples": len(rows),
            "optimizer_exposures": steps * len(rows),
        }
        for rows in groups
    ]
    exposure_by_fact_count = Counter()
    exposure_by_schedule_signature = Counter()
    for rows in groups:
        for row in rows:
            exposure_by_fact_count[str(row[5])] += steps
            exposure_by_schedule_signature[row[12]] += steps
    started = time.perf_counter()
    model.train()
    first_group_balanced_loss = final_group_balanced_loss = None
    first_query_weighted_loss = final_query_weighted_loss = None
    for _ in range(steps):
        losses = torch.stack([
            run_group(model, rows, device, "learned")[0] for rows in groups
        ])
        group_balanced_loss = losses.mean()
        query_weighted_loss = (losses * group_size_tensor).sum() / group_size_tensor.sum()
        loss = query_weighted_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if first_group_balanced_loss is None:
            first_group_balanced_loss = float(group_balanced_loss.detach())
            first_query_weighted_loss = float(query_weighted_loss.detach())
        final_group_balanced_loss = float(group_balanced_loss.detach())
        final_query_weighted_loss = float(query_weighted_loss.detach())

    train_metrics = evaluate(model, train, device, "learned")
    controls = {
        mode: evaluate(model, ood, device, mode) for mode in CONTROL_MODES
    }
    report = {
        "protocol": "explicit-kv-overwrite-v5.1",
        "seed": seed,
        "trainable_parameters": model.count_parameters(),
        "steps": steps,
        "learning_rate": learning_rate,
        "dataset_seed": dataset_seed,
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "train_examples": len(train),
        "ood_examples": len(ood),
        "train_map_hashes": sorted(
            {x.metadata["map_hash"] for x in train}
        ),
        "ood_map_hashes": sorted({x.metadata["map_hash"] for x in ood}),
        "train_history_hashes": sorted(
            {x.metadata["history_hash"] for x in train}
        ),
        "ood_history_hashes": sorted(
            {x.metadata["history_hash"] for x in ood}
        ),
        "train_maps": len({x.metadata["map_id"] for x in train}),
        "ood_maps": len({x.metadata["map_id"] for x in ood}),
        "train_profiles": sorted(
            {x.metadata["update_profile"] for x in train}
        ),
        "ood_profiles": sorted({x.metadata["update_profile"] for x in ood}),
        "train_write_patterns": sorted(
            {x.metadata["write_pattern"] for x in train}
        ),
        "train_schedule_signatures": sorted(
            {x.metadata["schedule_signature"] for x in train}
        ),
        "train_schedule_signature_count": len(
            {x.metadata["schedule_signature"] for x in train}
        ),
        "ood_write_patterns": sorted(
            {x.metadata["write_pattern"] for x in ood}
        ),
        "ood_schedule_signatures": sorted(
            {x.metadata["schedule_signature"] for x in ood}
        ),
        "ood_schedule_signature_count": len(
            {x.metadata["schedule_signature"] for x in ood}
        ),
        "train_fact_counts": sorted(
            {int(x.metadata["unique_fact_count"]) for x in train}
        ),
        "ood_fact_counts": sorted(
            {int(x.metadata["unique_fact_count"]) for x in ood}
        ),
        "key_alphabet": KEYS,
        "value_alphabet": VALUES,
        "optimization_objectives": {
            "primary": "query_count_weighted",
            "first_group_balanced_loss": first_group_balanced_loss,
            "final_group_balanced_loss": final_group_balanced_loss,
            "first_query_weighted_loss": first_query_weighted_loss,
            "final_query_weighted_loss": final_query_weighted_loss,
        },
        "training_exposure": {
            "optimizer_steps": steps,
            "group_sample_counts": group_sample_counts,
            "query_exposures_by_fact_count": dict(sorted(exposure_by_fact_count.items())),
            "query_exposures_by_schedule_signature": dict(sorted(exposure_by_schedule_signature.items())),
        },
        "train": train_metrics,
        "inference_controls": controls,
        "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
        "elapsed_seconds": time.perf_counter() - started,
        "parameter_manifest": model.parameter_manifest(),
        "warning": (
            "Synthetic interleaved explicit-KV benchmark; not evidence of "
            "natural-language memory or general intelligence."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"learned-seed-{seed}"
    torch.save(
        {"model": model.state_dict(), "seed": seed, "read_mode": "learned"},
        output_dir / f"{stem}.pt",
    )
    (output_dir / f"{stem}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[17, 29, 43, 71, 101, 113, 127, 149, 173, 197],
    )
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dataset-seed", type=int, default=20261215)
    parser.add_argument(
        "--ood-fact-counts", nargs="+", type=int, default=[2, 4, 8, 16, 32]
    )
    parser.add_argument("--train-maps-per-cell", type=int, default=16)
    parser.add_argument("--ood-maps-per-cell", type=int, default=8)
    parser.add_argument("--schedule-pool-size", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/explicit-kv-overwrite-v5-1"),
    )
    args = parser.parse_args()
    if (
        not args.seeds
        or args.steps < 1
        or args.learning_rate <= 0
        or args.train_maps_per_cell < 1
        or args.ood_maps_per_cell < 1
        or args.schedule_pool_size < 1
    ):
        raise SystemExit(
            "seeds, steps, learning rate, and map counts must be positive"
        )

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, ood = build_explicit_kv_overwrite_v5_1_splits(
        args.dataset_seed,
        train_fact_counts=(2, 4, 8),
        ood_fact_counts=tuple(args.ood_fact_counts),
        train_maps_per_cell=args.train_maps_per_cell,
        ood_maps_per_cell=args.ood_maps_per_cell,
        schedule_pool_size=args.schedule_pool_size,
    )
    reports = [
        run_seed(
            seed,
            args.steps,
            args.learning_rate,
            args.output_dir,
            train,
            ood,
            args.dataset_seed,
        )
        for seed in args.seeds
    ]
    modes = CONTROL_MODES
    summary = {
        "protocol": "explicit-kv-overwrite-v5.1",
        "dataset_seed": args.dataset_seed,
        "cell_count": len(reports),
        "fit_gate_passed_cells": sum(
            report["train_fit_gate_passed"] for report in reports
        ),
        "train_exact_mean": statistics.fmean(
            report["train"]["exact_match"] for report in reports
        ),
        "inference_controls": {
            mode: {
                "ood_exact_mean": statistics.fmean(
                    report["inference_controls"][mode]["exact_match"]
                    for report in reports
                ),
                "ood_map_macro_mean": statistics.fmean(
                    report["inference_controls"][mode]["map_macro_exact"]
                    for report in reports
                ),
                "by_query_type": {
                    query_type: statistics.fmean(
                        report["inference_controls"][mode]["by_query_type"][
                            query_type
                        ]["exact_match"]
                        for report in reports
                    )
                    for query_type in ("updated_key", "untouched_key")
                },
                "by_update_profile": {
                    profile: statistics.fmean(
                        report["inference_controls"][mode]["by_update_profile"][
                            profile
                        ]["exact_match"]
                        for report in reports
                    )
                    for profile in sorted(
                        reports[0]["inference_controls"][mode][
                            "by_update_profile"
                        ]
                    )
                },
                "by_fact_count": {
                    str(count): statistics.fmean(
                        report["inference_controls"][mode]["by_fact_count"][
                            str(count)
                        ]["exact_match"]
                        for report in reports
                    )
                    for count in args.ood_fact_counts
                },
            }
            for mode in modes
        },
        "reports": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "cell_count": summary["cell_count"],
                "fit_gate_passed_cells": summary["fit_gate_passed_cells"],
                "train_exact_mean": summary["train_exact_mean"],
                "inference_controls": summary["inference_controls"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
