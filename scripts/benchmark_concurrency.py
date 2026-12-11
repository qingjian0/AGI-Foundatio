"""Run a local concurrency benchmark sweep and write a JSON report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agi_ai.performance import benchmark_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("io", "cpu"), default="io")
    parser.add_argument("--tasks", type=int, default=40)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--io-delay", type=float, default=0.005)
    parser.add_argument("--cpu-rounds", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("performance/reports/latest.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = benchmark_sweep(
        workload=args.workload,
        task_count=args.tasks,
        worker_counts=args.workers,
        repeats=args.repeats,
        warmups=args.warmups,
        io_delay=args.io_delay,
        cpu_rounds=args.cpu_rounds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(args.output),
        "workload": report["workload"],
        "results": report["results"],
    }, indent=2))


if __name__ == "__main__":
    main()
