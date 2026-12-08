from __future__ import annotations

import argparse
import json

from agi_ai.uagi_017_identifiability import run_uagi_017_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the UAGI-017 identifiability and intervention-design benchmark."
    )
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--sample-count", type=int, default=128)
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("--seed-count must be positive")
    report = run_uagi_017_benchmark(
        tuple(range(args.seed_count)), sample_count=args.sample_count,
        decision_threshold=args.decision_threshold,
    )
    payload = {
        "seeds": list(report.seeds),
        "sample_count": report.sample_count,
        "decision_threshold": report.decision_threshold,
        "summaries": [
            {
                "strategy": item.strategy,
                "trials": item.trials,
                "resolved_rate": item.resolved_rate,
                "resolved_accuracy": item.resolved_accuracy,
                "abstention_rate": item.abstention_rate,
                "false_attribution_rate": item.false_attribution_rate,
            }
            for item in report.summaries
        ],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
