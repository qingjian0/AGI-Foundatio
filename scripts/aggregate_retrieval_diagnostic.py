"""Validate and aggregate factorized retrieval diagnostic reports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev

EXPECTED = {"EPI-005": "v1", "V2-024": "v2"}
SEEDS = (17, 29, 43)
METRICS = ("key_localization_accuracy", "value_copy_exact_match", "joint_exact_match", "byte_accuracy")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {candidate: {} for candidate in EXPECTED}
    for path in sorted(args.input_dir.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("schema_version") != "retrieval-diagnostic-v1":
            raise ValueError(f"wrong schema: {path.name}")
        candidate, seed = row["candidate_id"], int(row["seed"])
        if candidate not in EXPECTED or row["catalog"] != EXPECTED[candidate]:
            raise ValueError(f"unexpected candidate: {path.name}")
        if seed not in SEEDS or seed in reports[candidate]:
            raise ValueError(f"unexpected/duplicate seed: {path.name}")
        protocol = row["protocol"]
        if protocol["max_prompt_bytes"] > protocol["context_length"]:
            raise ValueError(f"context overflow: {path.name}")
        if protocol["condition_count"] != 27 or protocol["train_examples"] != 864 or protocol["ood_examples"] != 864:
            raise ValueError(f"factor grid mismatch: {path.name}")
        reports[candidate][seed] = row
    missing = [f"{c}/seed-{s}" for c in EXPECTED for s in SEEDS if s not in reports[c]]
    if missing:
        raise ValueError(f"missing reports: {missing}")
    ranked = []
    for candidate, by_seed in reports.items():
        ordered = [by_seed[s] for s in SEEDS]
        summary = {"candidate_id": candidate, "catalog": EXPECTED[candidate]}
        for split in ("train", "ood"):
            summary[split] = {}
            for metric in METRICS:
                values = [float(r[split][metric]) for r in ordered]
                summary[split][metric] = {"mean": fmean(values), "stddev": pstdev(values)}
            conditions = {}
            keys = sorted(ordered[0][split]["by_condition"])
            for key in keys:
                conditions[key] = {}
                for metric in METRICS:
                    values = [float(r[split]["by_condition"][key][metric]) for r in ordered]
                    conditions[key][metric] = {"mean": fmean(values), "stddev": pstdev(values)}
            summary[split]["by_condition"] = conditions
        ranked.append(summary)
    ranked.sort(key=lambda x: (-x["ood"]["joint_exact_match"]["mean"],
                               -x["ood"]["key_localization_accuracy"]["mean"]))
    output = {"schema_version": "retrieval-diagnostic-summary-v1",
              "candidate_count": len(ranked), "seed_count": len(SEEDS),
              "report_count": sum(len(v) for v in reports.values()),
              "seeds": list(SEEDS), "ranked_candidates": ranked,
              "warning": "Factorized synthetic retrieval diagnostic; not a general intelligence measurement."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate_count": 2, "report_count": 6, "top": ranked[0]["candidate_id"],
                      "ood_joint": ranked[0]["ood"]["joint_exact_match"]["mean"],
                      "output": str(args.output)}), flush=True)

if __name__ == "__main__":
    main()
