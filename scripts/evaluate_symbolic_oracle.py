"""Run the prompt-only symbolic oracle against both benchmark splits."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from agi_ai.benchmark import build_suite
from agi_ai.symbolic_oracle import solve_example


def evaluate(examples):
    totals = defaultdict(lambda: [0, 0])
    failures = []
    for item in examples:
        prediction = solve_example(item)
        totals[item.task][1] += 1
        totals[item.task][0] += int(prediction == item.target)
        if prediction != item.target and len(failures) < 20:
            failures.append({
                "task": item.task,
                "prompt": item.prompt,
                "expected": item.target,
                "prediction": prediction,
            })
    return {
        "exact_match": sum(v[0] for v in totals.values()) / max(1, sum(v[1] for v in totals.values())),
        "per_task": {
            task: {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1]}
            for task, v in sorted(totals.items())
        },
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--examples-per-task", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    train, ood = build_suite(args.seed, args.examples_per_task)
    report = {
        "protocol": "synthetic-task-v0-symbolic-oracle",
        "seed": args.seed,
        "examples_per_task": args.examples_per_task,
        "train": evaluate(train),
        "ood": evaluate(ood),
    }
    encoded = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    if report["train"]["exact_match"] != 1.0 or report["ood"]["exact_match"] != 1.0:
        raise SystemExit("symbolic oracle failed benchmark contract")


if __name__ == "__main__":
    main()
