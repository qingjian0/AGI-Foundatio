"""Run a small-sample memorization-versus-generalization diagnostic.

UAGI-020 asks whether the exact-budget Foundation candidates can first fit a
tiny causal-identifiability training set before interpreting OOD failure as a
generalization problem. It reuses the UAGI-018 task, trainer, and evaluation
protocol; no model architecture or parameter budget is changed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from agi_ai.uagi_018_capability_pilot import (
    aggregate_baseline,
    aggregate_seed_results,
    configure_determinism,
    run_seed,
)

VARIANTS = {
    "a": "a_recurrent_up_x0.1",
    "b": "b_recurrent_x0.1",
}
PARAMETER_BUDGET = 129_600
ALWAYS_ABSTAIN_EXACT = 4.0 / 9.0


def interpret_fit_transfer(train_exact: float, ood_exact: float) -> str:
    """Classify the diagnostic without selecting a model or claiming capability."""
    if not 0.0 <= train_exact <= 1.0 or not 0.0 <= ood_exact <= 1.0:
        raise ValueError("exact-match metrics must be in [0, 1]")
    if train_exact < 0.8:
        return "training_fit_not_established"
    if ood_exact <= ALWAYS_ABSTAIN_EXACT:
        return "training_fit_without_baseline_exceeding_transfer"
    return "preliminary_transfer_signal_requires_replication"


def run_gate(
    seeds: list[int],
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    max_new_bytes: int,
    device: torch.device,
    cpu_threads: int,
) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    configure_determinism(cpu_threads=cpu_threads, deterministic=True)

    results = {}
    baseline_rows = []
    for candidate, variant in VARIANTS.items():
        rows = [
            run_seed(
                candidate,
                seed,
                initialization_variant=variant,
                steps=steps,
                batch_size=batch_size,
                examples_per_split=9,
                learning_rate=learning_rate,
                max_new_bytes=max_new_bytes,
                device=device,
            )
            for seed in seeds
        ]
        if any(row["trainable_parameters"] != PARAMETER_BUDGET for row in rows):
            raise RuntimeError("candidate violated the exact Foundation parameter budget")
        baseline_rows.extend(rows)
        train = aggregate_seed_results(rows, "train")
        ood = aggregate_seed_results(rows, "ood")
        results[candidate] = {
            "variant": variant,
            "trainable_parameters": rows[0]["trainable_parameters"],
            "train": train,
            "ood": ood,
            "initial_ood": aggregate_seed_results(
                [{"initial_ood": row["initial_ood"]} for row in rows],
                "initial_ood",
            ),
            "interpretation": interpret_fit_transfer(
                train["exact_match"]["mean"], ood["exact_match"]["mean"]
            ),
            "per_seed": rows,
        }

    return {
        "protocol": "UAGI-020-small-sample-fit-transfer-gate",
        "seeds": seeds,
        "steps": steps,
        "batch_size": batch_size,
        "examples_per_split": 9,
        "learning_rate": learning_rate,
        "device": str(device),
        "budget_per_candidate": PARAMETER_BUDGET,
        "variants": VARIANTS,
        "always_abstain_baseline": aggregate_baseline(baseline_rows),
        "results": results,
        "interpretation_guardrail": (
            "A tiny-set fit is only an optimization/expressivity diagnostic. "
            "OOD transfer on nine examples is highly uncertain. Do not select a "
            "candidate or claim general reasoning/AGI from this experiment."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29])
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-new-bytes", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument(
        "--report", type=Path,
        default=Path("experiments/uagi-020/report.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_gate(
        args.seeds,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_new_bytes=args.max_new_bytes,
        device=torch.device(args.device),
        cpu_threads=args.cpu_threads,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        candidate: {
            "interpretation": value["interpretation"],
            "train_exact_match": value["train"]["exact_match"]["mean"],
            "train_forced_exact_match": value["train"]["forced_choice"]["exact_match"]["mean"],
            "ood_exact_match": value["ood"]["exact_match"]["mean"],
            "ood_forced_exact_match": value["ood"]["forced_choice"]["exact_match"]["mean"],
            "ood_macro_accuracy": value["ood"]["macro_scenario_accuracy"]["mean"],
            "ood_false_attribution": value["ood"]["false_attribution_rate"]["mean"],
        }
        for candidate, value in report["results"].items()
    }
    print(json.dumps({
        "report": str(args.report),
        "always_abstain_exact_match": (
            report["always_abstain_baseline"]["exact_match"]["mean"]
        ),
        "results": compact,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
