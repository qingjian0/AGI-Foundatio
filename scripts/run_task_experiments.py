"""Run matched multi-seed task experiments for Foundation candidates A and B.

Each run uses the same deterministic task suite, optimizer budget, and seed.
This orchestrator reports per-seed results and Student-t confidence intervals;
it does not claim that a small synthetic benchmark measures general intelligence.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

# Two-sided 95% Student-t critical values for df=1..30. For larger samples,
# 1.96 is a conservative-enough normal approximation for this pilot report.
_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def summarize(values: list[float]) -> dict[str, float | int | str]:
    """Summarize independent seed scores with a two-sided 95% t interval."""
    if not values:
        raise ValueError("at least one seed score is required")
    mean = statistics.fmean(values)
    if len(values) == 1:
        return {
            "n": 1, "mean": mean, "sample_std": 0.0,
            "ci95_low": mean, "ci95_high": mean,
            "ci95_note": "not estimable from one seed",
        }
    std = statistics.stdev(values)
    margin = _T975.get(len(values) - 1, 1.96) * std / math.sqrt(len(values))
    return {
        "n": len(values), "mean": mean, "sample_std": std,
        "ci95_low": max(0.0, mean - margin),
        "ci95_high": min(1.0, mean + margin),
        "ci95_note": "Student-t" if len(values) <= 31 else "normal approximation",
    }


def aggregate(reports: list[dict[str, Any]], split: str) -> dict[str, Any]:
    """Aggregate global and per-task exact-match scores across seeds."""
    if not reports:
        raise ValueError("at least one report is required")
    global_scores = [float(report[split]["exact_match"]) for report in reports]
    task_names = sorted(reports[0][split]["per_task"])
    if any(sorted(report[split]["per_task"]) != task_names for report in reports):
        raise ValueError("task sets differ between seed reports")
    per_task = {
        task: summarize(
            [float(report[split]["per_task"][task]["accuracy"]) for report in reports]
        )
        for task in task_names
    }
    teacher_forced = summarize([
        float(report[split]["teacher_forced"]["byte_accuracy"]) for report in reports
    ])
    positions = sorted(reports[0][split]["teacher_forced"]["per_position"])
    if any(sorted(report[split]["teacher_forced"]["per_position"]) != positions for report in reports):
        raise ValueError("teacher-forced target positions differ between seed reports")
    per_position = {
        position: summarize([
            float(report[split]["teacher_forced"]["per_position"][position]["accuracy"])
            for report in reports
        ])
        for position in positions
    }
    return {
        "overall": summarize(global_scores),
        "per_task": per_task,
        "teacher_forced_byte_accuracy": teacher_forced,
        "teacher_forced_per_position": per_position,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", choices=("a", "b"), default=["a", "b"])
    parser.add_argument("--task", choices=("delayed_retrieval", "compositional_rules", "causal_intervention", "grid_planning", "selective_unknown"), default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 71, 101])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples-per-task", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-new-bytes", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/task-v0"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("seeds must be non-empty and unique")
    if min(args.steps, args.batch_size, args.examples_per_task, args.max_new_bytes) < 1:
        raise SystemExit("steps, batch-size, examples-per-task, and max-new-bytes must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer = Path(__file__).with_name("train_task_model.py")
    summary: dict[str, Any] = {
        "protocol": "synthetic-task-v0",
        "task": args.task or "all",
        "seeds": args.seeds,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "examples_per_task": args.examples_per_task,
        "learning_rate": args.learning_rate,
        "max_new_bytes": args.max_new_bytes,
        "device": args.device,
        "candidates": {},
        "warning": "Synthetic pilot only; seed intervals do not establish general intelligence.",
    }

    for candidate in args.candidates:
        reports = []
        for seed in args.seeds:
            stem = f"candidate-{candidate}-seed-{seed}"
            report_path = args.output_dir / f"{stem}.json"
            checkpoint_path = args.output_dir / f"{stem}.pt"
            command = [
                sys.executable, str(trainer),
                "--candidate", candidate,
                "--steps", str(args.steps),
                "--batch-size", str(args.batch_size),
                "--examples-per-task", str(args.examples_per_task),
                "--seed", str(seed),
                "--learning-rate", str(args.learning_rate),
                "--max-new-bytes", str(args.max_new_bytes),
                "--device", args.device,
                "--checkpoint", str(checkpoint_path),
                "--report", str(report_path),
            ]
            if args.task is not None:
                command.extend(["--task", args.task])
            subprocess.run(command, check=True)
            with report_path.open(encoding="utf-8") as handle:
                reports.append(json.load(handle))
            print(json.dumps({
                "candidate": candidate, "seed": seed,
                "report": str(report_path),
                "ood_exact_match": reports[-1]["ood"]["exact_match"],
            }), flush=True)

        parameter_counts = {int(report["trainable_parameters"]) for report in reports}
        if len(parameter_counts) != 1:
            raise ValueError(f"candidate {candidate} parameter count changed across seeds")
        summary["candidates"][candidate] = {
            "trainable_parameters": parameter_counts.pop(),
            "train": aggregate(reports, "train"),
            "ood": aggregate(reports, "ood"),
            "per_seed": reports,
        }

    if len(summary["candidates"]) == 2:
        budgets = {
            result["trainable_parameters"] for result in summary["candidates"].values()
        }
        if len(budgets) != 1:
            raise ValueError(f"candidate parameter budgets are not matched: {sorted(budgets)}")

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(summary_path)}), flush=True)


if __name__ == "__main__":
    main()
