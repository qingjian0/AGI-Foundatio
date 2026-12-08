"""Run the UAGI-016 nuisance and family-wise calibration benchmark."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from agi_ai.uagi_016_robustness import run_uagi_016_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--calibration-trials", type=int, default=200)
    parser.add_argument("--validation-trials", type=int, default=200)
    parser.add_argument("--sample-count", type=int, default=64)
    args = parser.parse_args()
    if args.seed_count < 3:
        parser.error("--seed-count must be at least 3")
    report = run_uagi_016_benchmark(
        range(args.seed_count),
        sample_count=args.sample_count,
        calibration_trials=args.calibration_trials,
        validation_trials=args.validation_trials,
    )
    print(json.dumps({
        "seed_count": len(report.seeds),
        "sample_count": report.sample_count,
        "target_false_alarm_rate": report.target_false_alarm_rate,
        "calibration_trials": report.calibration_trials,
        "validation_trials": report.validation_trials,
        "null_regimes": [asdict(item) for item in report.null_regimes],
        "summaries": [asdict(item) for item in report.summaries],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
