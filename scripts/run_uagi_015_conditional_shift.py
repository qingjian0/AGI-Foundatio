"""Run the UAGI-015 conditional and joint-distribution stress benchmark."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from agi_ai.uagi_015_conditional_shift import run_uagi_015_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-count", type=int, default=60)
    parser.add_argument("--calibration-trials", type=int, default=200)
    parser.add_argument("--validation-trials", type=int, default=200)
    parser.add_argument("--sample-count", type=int, default=64)
    args = parser.parse_args()
    if args.seed_count < 3:
        parser.error("--seed-count must be at least 3")

    report = run_uagi_015_benchmark(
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
                "calibration": {
                    "marginal_ks": asdict(report.marginal_ks_calibration),
                    "conditional": asdict(report.conditional_calibration),
                    "joint_input": asdict(report.joint_input_calibration),
                },
                "validation": {
                    "marginal_ks": asdict(report.marginal_ks_validation),
                    "conditional": asdict(report.conditional_validation),
                    "joint_input": asdict(report.joint_input_validation),
                },
                "summaries": [asdict(summary) for summary in report.summaries],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
