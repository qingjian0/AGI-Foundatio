"""Aggregate frozen UAGI-025 candidate-likelihood summaries across seeds."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
         6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("at least one seed metric is required")
    mean = statistics.fmean(values)
    if len(values) == 1:
        return {
            "n_seeds": 1, "mean": mean, "sample_std": 0.0,
            "ci95_low": None, "ci95_high": None,
            "ci95_method": "not estimable from one seed",
        }
    std = statistics.stdev(values)
    critical = _T975.get(len(values) - 1, 1.96)
    margin = critical * std / math.sqrt(len(values))
    return {
        "n_seeds": len(values), "mean": mean, "sample_std": std,
        "ci95_low": mean - margin, "ci95_high": mean + margin,
        "ci95_method": "Student-t" if len(values) <= 11 else "normal approximation",
    }


def aggregate_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    if not summaries:
        raise ValueError("no candidate-likelihood summaries found")
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for summary in summaries:
        if summary.get("track") != "frozen_zero_shot_candidate_likelihood":
            raise ValueError("input contains a summary from the wrong evaluation track")
        key = (
            str(summary["model_id"]),
            str(summary["model_revision"]),
            str(summary["dataset_split"]),
        )
        grouped[key].append(summary)

    results = []
    for (model_id, revision, split), rows in sorted(grouped.items()):
        seeds = [int(row["dataset_seed"]) for row in rows]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"duplicate model/split/seed result: {model_id} {split}")
        generator_versions = {row["dataset_generator_version"] for row in rows}
        if len(generator_versions) != 1:
            raise ValueError(f"dataset generator versions differ for {model_id} {split}")
        task_names = sorted(rows[0]["per_task"])
        for row in rows:
            if sorted(row["per_task"]) != task_names:
                raise ValueError(f"task sets differ for {model_id} {split}")
        task_metrics = {}
        for task in task_names:
            task_rows = [row["per_task"][task] for row in rows]
            if len({int(item["total"]) for item in task_rows}) != 1:
                raise ValueError(f"per-task sample counts differ for {model_id} {split} {task}")
            task_metrics[task] = {
                "candidate_ranking_accuracy": summarize(
                    [float(item["candidate_ranking_accuracy"]) for item in task_rows]
                ),
                "mean_best_valid_rank": summarize(
                    [float(item["mean_best_valid_rank"]) for item in task_rows]
                ),
                "examples_per_seed": int(task_rows[0]["total"]),
            }
        results.append({
            "model_id": model_id,
            "model_revision": revision,
            "split": split,
            "dataset_generator_version": next(iter(generator_versions)),
            "seeds": sorted(seeds),
            "split_sha256_by_seed": {
                str(row["dataset_seed"]): row["dataset_split_sha256"] for row in rows
            },
            "examples_per_seed": int(rows[0]["example_count"]),
            "candidate_ranking_accuracy": summarize(
                [float(row["candidate_ranking_accuracy"]) for row in rows]
            ),
            "mean_best_valid_rank": summarize(
                [float(row["mean_best_valid_rank"]) for row in rows]
            ),
            "per_task": task_metrics,
        })
    return {
        "protocol": "uagi025-candidate-likelihood-seed-aggregate-v1",
        "model_split_groups": len(results),
        "results": results,
        "interpretation": (
            "Seed-level summary for a narrow synthetic-task likelihood diagnostic; "
            "not a general intelligence score or leaderboard claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.input_dir.rglob("*-ranking-summary.json"))
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    report = aggregate_summaries(summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "summary_files": len(files),
        "model_split_groups": report["model_split_groups"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
