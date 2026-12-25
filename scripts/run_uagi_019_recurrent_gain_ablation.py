"""Run predeclared recurrent-gain ablations under the exact Foundation budget.

UAGI-019 changes only the scale of existing recurrent tensors. It does not add
parameters or select an architecture. Results are diagnostic, not an AGI claim.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from agi_ai.uagi_018_capability_pilot import (
    aggregate_baseline,
    aggregate_seed_results,
    configure_determinism,
    run_seed,
)

VARIANTS = {
    "a": ("baseline", "a_recurrent_up_x0.1", "a_recurrent_up_x0.01"),
    "b": ("baseline", "b_recurrent_x0.5", "b_recurrent_x0.1"),
}


def run_ablation(
    seeds: list[int],
    *,
    steps: int,
    batch_size: int,
    examples_per_split: int,
    learning_rate: float,
    max_new_bytes: int,
    device: torch.device,
    cpu_threads: int,
) -> dict:
    configure_determinism(cpu_threads=cpu_threads, deterministic=True)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    results = {}
    baseline_rows = []
    for candidate, variants in VARIANTS.items():
        results[candidate] = {}
        for variant in variants:
            rows = [
                run_seed(
                    candidate,
                    seed,
                    initialization_variant=variant,
                    steps=steps,
                    batch_size=batch_size,
                    examples_per_split=examples_per_split,
                    learning_rate=learning_rate,
                    max_new_bytes=max_new_bytes,
                    device=device,
                )
                for seed in seeds
            ]
            if variant == "baseline":
                baseline_rows.extend(rows)
            gradient_traces = [row["gradient_norm_trace_before_clip"] for row in rows]
            flattened = [value for trace in gradient_traces for value in trace]
            results[candidate][variant] = {
                "trainable_parameters": rows[0]["trainable_parameters"],
                "recurrent_gain": rows[0]["recurrent_gain"],
                "recurrent_operator_spectral_norm": {
                    "mean": statistics.fmean(row["recurrent_operator_spectral_norm"] for row in rows),
                    "per_seed": [row["recurrent_operator_spectral_norm"] for row in rows],
                },
                "gradient_norm_before_clip": {
                    "median": statistics.median(flattened),
                    "maximum": max(flattened),
                    "steps_above_1": sum(value > 1.0 for value in flattened),
                    "steps_above_1e3": sum(value > 1e3 for value in flattened),
                    "steps_above_1e6": sum(value > 1e6 for value in flattened),
                    "total_steps": len(flattened),
                },
                "ood": aggregate_seed_results(rows, "ood"),
                "per_seed": rows,
            }
    return {
        "protocol": "UAGI-019-recurrent-gain-ablation",
        "seeds": seeds,
        "steps": steps,
        "batch_size": batch_size,
        "examples_per_split": examples_per_split,
        "learning_rate": learning_rate,
        "device": str(device),
        "budget_per_candidate": 129_600,
        "variants": VARIANTS,
        "always_abstain_baseline": aggregate_baseline(baseline_rows),
        "results": results,
        "interpretation_guardrail": (
            "Compare matched seeds and OOD metrics. Gradient reduction or lower NLL "
            "alone is not evidence of improved causal-identifiability capability. "
            "No architecture is selected by this ablation."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29])
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--examples-per-split", type=int, default=27)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-new-bytes", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--report", type=Path, default=Path("experiments/uagi-019/report.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_ablation(
        args.seeds,
        steps=args.steps,
        batch_size=args.batch_size,
        examples_per_split=args.examples_per_split,
        learning_rate=args.learning_rate,
        max_new_bytes=args.max_new_bytes,
        device=torch.device(args.device),
        cpu_threads=args.cpu_threads,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        candidate: {
            variant: {
                "ood_exact_match": result["ood"]["exact_match"]["mean"],
                "ood_macro_accuracy": result["ood"]["macro_scenario_accuracy"]["mean"],
                "false_attribution_rate": result["ood"]["false_attribution_rate"]["mean"],
                "median_gradient_norm": result["gradient_norm_before_clip"]["median"],
                "max_gradient_norm": result["gradient_norm_before_clip"]["maximum"],
                "recurrent_operator_spectral_norm": result["recurrent_operator_spectral_norm"]["mean"],
            }
            for variant, result in variants.items()
        }
        for candidate, variants in report["results"].items()
    }
    print(json.dumps({"report": str(args.report), "results": compact}, indent=2), flush=True)


if __name__ == "__main__":
    main()
