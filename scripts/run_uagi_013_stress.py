"""Run the deterministic UAGI-013 stress benchmark."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from agi_ai.uagi_013_stress import run_stress_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--candidate-budget", type=int, default=2)
    parser.add_argument("--minimum-held-out-gain", type=float, default=0.25)
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("--seed-count must be at least 1")

    report = run_stress_benchmark(
        range(args.seed_count),
        candidate_budget=args.candidate_budget,
        minimum_held_out_gain=args.minimum_held_out_gain,
    )
    print(
        json.dumps(
            {
                "seed_count": len(report.seeds),
                "candidate_budget": report.candidate_budget,
                "minimum_held_out_gain": report.minimum_held_out_gain,
                "trials": len(report.rows),
                "summaries": [asdict(summary) for summary in report.summaries],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
