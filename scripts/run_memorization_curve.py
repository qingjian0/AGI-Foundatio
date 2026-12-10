"""Run nested 1/2/4/8-example memorization curves with a fixed OOD set."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from scripts.run_task_experiments import aggregate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", choices=("a", "b"), default=["a", "b"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--sample-sizes", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--ood-examples-per-task", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-new-bytes", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/memorization-curve"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("seeds must be non-empty and unique")
    if not args.sample_sizes or any(size < 1 for size in args.sample_sizes):
        raise SystemExit("sample sizes must be positive")
    if len(set(args.sample_sizes)) != len(args.sample_sizes):
        raise SystemExit("sample sizes must be unique")
    if min(args.steps, args.batch_size, args.ood_examples_per_task, args.max_new_bytes) < 1:
        raise SystemExit("steps, batch size, OOD count, and generation cap must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer = Path(__file__).with_name("train_task_model.py")
    raw_reports: dict[str, dict[int, list[dict[str, Any]]]] = {}
    summary: dict[str, Any] = {
        "protocol": "synthetic-delayed-retrieval-nested-memorization-v1",
        "seeds": args.seeds,
        "sample_sizes_per_task": args.sample_sizes,
        "fixed_ood_examples_per_task": args.ood_examples_per_task,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_new_bytes": args.max_new_bytes,
        "candidates": {},
        "warning": "Synthetic diagnostic only; no general-intelligence claim.",
    }

    for candidate in args.candidates:
        raw_reports[candidate] = {}
        for size in args.sample_sizes:
            reports = []
            for seed in args.seeds:
                stem = f"candidate-{candidate}-n{size}-seed-{seed}"
                report_path = args.output_dir / f"{stem}.json"
                checkpoint_path = args.output_dir / f"{stem}.pt"
                command = [
                    sys.executable, str(trainer),
                    "--candidate", candidate,
                    "--task", "delayed_retrieval",
                    "--seed", str(seed),
                    "--steps", str(args.steps),
                    "--batch-size", str(args.batch_size),
                    "--examples-per-task", str(max(size, args.ood_examples_per_task)),
                    "--train-examples-per-task", str(size),
                    "--ood-examples-per-task", str(args.ood_examples_per_task),
                    "--learning-rate", str(args.learning_rate),
                    "--max-new-bytes", str(args.max_new_bytes),
                    "--device", args.device,
                    "--checkpoint", str(checkpoint_path),
                    "--report", str(report_path),
                ]
                subprocess.run(command, check=True)
                with report_path.open(encoding="utf-8") as handle:
                    report = json.load(handle)
                reports.append(report)
                print(json.dumps({
                    "candidate": candidate,
                    "sample_size": size,
                    "seed": seed,
                    "train_exact_match": report["train"]["exact_match"],
                    "ood_exact_match": report["ood"]["exact_match"],
                    "report": str(report_path),
                }), flush=True)
            raw_reports[candidate][size] = reports

        summary["candidates"][candidate] = {
            str(size): {
                "train": aggregate(raw_reports[candidate][size], "train"),
                "ood": aggregate(raw_reports[candidate][size], "ood"),
                "mean_elapsed_seconds": statistics.fmean(
                    float(item["elapsed_seconds"]) for item in raw_reports[candidate][size]
                ),
                "per_seed": raw_reports[candidate][size],
            }
            for size in args.sample_sizes
        }

    output = args.output_dir / "summary.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(output)}), flush=True)


if __name__ == "__main__":
    main()
