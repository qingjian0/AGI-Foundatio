"""Run the deterministic UAGI-012 candidate-search comparison."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from agi_ai.candidate_search_benchmark import run_candidate_search_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--candidate-budget", type=int, default=2)
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("--seed-count must be at least 1")

    report = run_candidate_search_benchmark(
        range(args.seed_count),
        candidate_budget=args.candidate_budget,
    )
    print(
        json.dumps(
            {
                "seed_count": len(report.seeds),
                "candidate_budget": report.candidate_budget,
                "trials_per_strategy": len(report.rows) // 3,
                "summaries": [asdict(summary) for summary in report.summaries],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
