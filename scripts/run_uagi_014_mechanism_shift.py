"""Run the UAGI-014 same-support mechanism-shift benchmark."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from agi_ai.uagi_014_mechanism_shift import run_uagi_014_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--calibration-trials", type=int, default=200)
    parser.add_argument("--validation-trials", type=int, default=200)
    parser.add_argument("--sample-count", type=int, default=64)
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("--seed-count must be at least 1")

    report = run_uagi_014_benchmark(
        range(args.seed_count),
        sample_count=args.sample_count,
        calibration_trials=args.calibration_trials,
        validation_trials=args.validation_trials,
    )
    print(
        json.dumps(
            {
                "seed_count": len(report.seeds),
                "sample_count": report.sample_count,
                "minimum_held_out_gain": report.minimum_held_out_gain,
                "calibration": asdict(report.calibration),
                "validation": asdict(report.validation),
                "summaries": [asdict(summary) for summary in report.summaries],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
