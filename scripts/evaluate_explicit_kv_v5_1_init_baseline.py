"""Evaluate Candidate C v5.1 at random initialization (zero optimizer updates)."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import torch

from agi_ai.explicit_kv_memory_overwrite import ExplicitKVOverwriteMemoryModel
from agi_ai.explicit_kv_overwrite_v5_1_retrieval import (
    build_explicit_kv_overwrite_v5_1_splits,
)
from scripts.run_explicit_kv_overwrite_v5_1 import CONTROL_MODES, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--dataset-seed", type=int, required=True)
    parser.add_argument("--fact-counts", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--signatures-per-cell", type=int, default=8)
    parser.add_argument("--replicas-per-signature", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    random.seed(args.model_seed)
    torch.manual_seed(args.model_seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")

    train, ood = build_explicit_kv_overwrite_v5_1_splits(
        args.dataset_seed,
        fact_counts=tuple(args.fact_counts),
        signatures_per_cell=args.signatures_per_cell,
        replicas_per_signature=args.replicas_per_signature,
    )
    model = ExplicitKVOverwriteMemoryModel(read_mode="learned").to(device)

    train_metrics = evaluate(model, train, device, "learned", args.model_seed)
    controls = {
        mode: evaluate(model, ood, device, mode, args.model_seed + 100_000)
        for mode in CONTROL_MODES
    }
    train_signatures = {x.metadata["schedule_signature"] for x in train}
    ood_signatures = {x.metadata["schedule_signature"] for x in ood}
    train_maps = {x.metadata["map_hash"] for x in train}
    ood_maps = {x.metadata["map_hash"] for x in ood}
    train_histories = {x.metadata["history_hash"] for x in train}
    ood_histories = {x.metadata["history_hash"] for x in ood}
    assert not (train_signatures & ood_signatures)
    assert not (train_maps & ood_maps)
    assert not (train_histories & ood_histories)
    assert model.count_parameters() == 129600

    learned = controls["learned"]
    latest = controls["latest_slot"]
    report = {
        "protocol": "explicit-kv-overwrite-v5.1",
        "training_budget": "zero_optimizer_updates",
        "steps": 0,
        "model_seed": args.model_seed,
        "dataset_seed": args.dataset_seed,
        "trainable_parameters": model.count_parameters(),
        "train_examples": len(train),
        "ood_examples": len(ood),
        "train_schedule_signature_count": len(train_signatures),
        "ood_schedule_signature_count": len(ood_signatures),
        "schedule_signature_intersection_count": len(train_signatures & ood_signatures),
        "train_map_hashes": sorted(train_maps),
        "ood_map_hashes": sorted(ood_maps),
        "train_history_hashes": sorted(train_histories),
        "ood_history_hashes": sorted(ood_histories),
        "train": train_metrics,
        "ood_controls": controls,
        "paired_learned_minus_latest_slot": {
            "micro_exact_match_delta": (learned["correct"] - latest["correct"]) / len(ood),
            "map_macro_exact_match_delta": learned["map_macro_exact"] - latest["map_macro_exact"],
        },
        "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
        "warning": "Random-initialization baseline; zero optimizer updates; synthetic byte-symbol benchmark only.",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_seed": args.model_seed,
            "dataset_seed": args.dataset_seed,
            "read_mode": "learned",
            "optimizer_updates": 0,
        },
        args.output_dir / f"model-{args.model_seed}-data-{args.dataset_seed}.pt",
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps({"run_count": 1, "reports": [report]}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "steps": 0,
        "model_seed": args.model_seed,
        "dataset_seed": args.dataset_seed,
        "train_exact": train_metrics["exact_match"],
        "ood_learned_exact": learned["exact_match"],
        "ood_latest_slot_exact": latest["exact_match"],
        "parameters": model.count_parameters(),
    }), flush=True)


if __name__ == "__main__":
    main()
