"""Run UAGI-020 small-sample fit-versus-transfer diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from agi_ai.uagi_020_overfit_generalization_gate import run_gate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29])
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-new-bytes", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--report", type=Path, default=Path("experiments/uagi-020/report.json"))
    args = parser.parse_args()

    report = run_gate(
        args.seeds,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_new_bytes=args.max_new_bytes,
        device=torch.device(args.device),
        cpu_threads=args.cpu_threads,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {
        candidate: {
            "interpretation": item["interpretation"],
            "train_exact_match": item["train"]["exact_match"]["mean"],
            "ood_exact_match": item["ood"]["exact_match"]["mean"],
            "ood_forced_exact_match": item["ood"]["forced_choice"]["exact_match"]["mean"],
            "ood_macro_accuracy": item["ood"]["macro_scenario_accuracy"]["mean"],
            "ood_false_attribution": item["ood"]["false_attribution_rate"]["mean"],
        }
        for candidate, item in report["results"].items()
    }
    print(json.dumps({
        "report": str(args.report),
        "always_abstain_exact_match": report["always_abstain_baseline"]["exact_match"]["mean"],
        "results": summary,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
