"""Audit cross-model dataset parity for frozen UAGI-025 candidate runs."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def audit_summaries(
    summaries: list[dict[str, Any]],
    *,
    expected_seeds: set[int] | None = None,
    expected_splits: set[str] | None = None,
) -> dict[str, Any]:
    if not summaries:
        raise ValueError("no candidate summaries supplied")

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, int, str]] = set()
    generator_versions: set[str] = set()

    for row in summaries:
        if row.get("track") != "frozen_zero_shot_candidate_likelihood":
            raise ValueError("summary belongs to an incompatible evaluation track")
        model = str(row["model_id"])
        revision = str(row["model_revision"])
        seed = int(row["dataset_seed"])
        split = str(row["dataset_split"])
        key = (model, seed, split)
        if key in seen:
            raise ValueError(f"duplicate model/seed/split summary: {key}")
        seen.add(key)
        if not revision:
            raise ValueError(f"empty model revision for {model}")
        by_model[model].append(row)
        by_dataset[(seed, split)].append(row)
        generator_versions.add(str(row["dataset_generator_version"]))

    if len(generator_versions) != 1:
        raise ValueError("dataset generator versions differ across candidate summaries")

    all_seeds = expected_seeds or {int(row["dataset_seed"]) for row in summaries}
    all_splits = expected_splits or {str(row["dataset_split"]) for row in summaries}
    expected_pairs = {(seed, split) for seed in all_seeds for split in all_splits}
    models = sorted(by_model)

    for model, rows in sorted(by_model.items()):
        revisions = {str(row["model_revision"]) for row in rows}
        if len(revisions) != 1:
            raise ValueError(f"model revision changed across runs for {model}")
        actual_pairs = {
            (int(row["dataset_seed"]), str(row["dataset_split"])) for row in rows
        }
        if actual_pairs != expected_pairs:
            missing = sorted(expected_pairs - actual_pairs)
            extra = sorted(actual_pairs - expected_pairs)
            raise ValueError(
                f"incomplete model matrix for {model}: missing={missing}, extra={extra}"
            )

    parity_checks = 0
    for pair, rows in sorted(by_dataset.items()):
        if pair not in expected_pairs:
            raise ValueError(f"unexpected seed/split pair: {pair}")
        reference = rows[0]
        reference_hash = reference["dataset_split_sha256"]
        reference_manifest = reference["dataset_manifest_sha256"]
        reference_count = int(reference["example_count"])
        reference_tasks = {
            task: int(metrics["total"])
            for task, metrics in reference["per_task"].items()
        }
        for row in rows[1:]:
            if row["dataset_split_sha256"] != reference_hash:
                raise ValueError(f"split SHA-256 mismatch across models for {pair}")
            if row["dataset_manifest_sha256"] != reference_manifest:
                raise ValueError(f"dataset manifest SHA-256 mismatch across models for {pair}")
            if int(row["example_count"]) != reference_count:
                raise ValueError(f"example count mismatch across models for {pair}")
            task_counts = {
                task: int(metrics["total"])
                for task, metrics in row["per_task"].items()
            }
            if task_counts != reference_tasks:
                raise ValueError(f"per-task sample counts mismatch across models for {pair}")
            parity_checks += 1

    return {
        "protocol": "uagi025-cross-model-dataset-parity-v1",
        "status": "pass",
        "models": models,
        "model_count": len(models),
        "seeds": sorted(all_seeds),
        "splits": sorted(all_splits),
        "summary_count": len(summaries),
        "dataset_pairs_checked": len(by_dataset),
        "cross_model_parity_checks": parity_checks,
        "generator_version": next(iter(generator_versions)),
        "scope_note": (
            "Verifies identical dataset bytes and sample counts across frozen-model runs; "
            "does not assess model quality or statistical ranking."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", default="17,29,43")
    parser.add_argument("--splits", default="dev,test,ood")
    args = parser.parse_args()

    files = sorted(args.input_dir.rglob("*-ranking-summary.json"))
    summaries = [
        json.loads(path.read_text(encoding="utf-8")) for path in files
    ]
    report = audit_summaries(
        summaries,
        expected_seeds={int(value) for value in args.seeds.split(",") if value},
        expected_splits={value for value in args.splits.split(",") if value},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "summary_count": len(files),
        "model_count": report["model_count"],
        "status": report["status"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
