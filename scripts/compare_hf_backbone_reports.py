"""Aggregate Hugging Face smoke and cognitive JSON reports without hiding run-level data.

Example:
    python scripts/compare_hf_backbone_reports.py --input-dir /kaggle/working --output /kaggle/working/hf-backbone-comparison.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"report must contain a JSON object: {path}")
    return value


def _identity(report: dict[str, Any]) -> tuple[str, str]:
    model_id = report.get("model_id")
    revision = report.get("revision") or report.get("requested_revision") or "unknown"
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("report is missing a non-empty model_id")
    return model_id, str(revision)


def _macro_for_split(metrics: dict[str, Any], split: str) -> float | None:
    values = [
        float(value["exact_match"])
        for key, value in metrics.items()
        if key.startswith(f"{split}/") and isinstance(value, dict)
        and isinstance(value.get("exact_match"), (int, float))
    ]
    return statistics.mean(values) if values else None


def collect_reports(input_dir: Path) -> dict[str, Any]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    smoke_paths = sorted(input_dir.rglob("*-smoke.json"))
    cognitive_paths = sorted(
        path for path in input_dir.rglob("*-summary.json")
        if "hf-cognitive" in path.parts or path.name.count("-seed-") == 1
    )

    for path in smoke_paths:
        report = _read_json(path)
        key = _identity(report)
        entry = grouped.setdefault(key, {
            "model_id": key[0], "revision": key[1],
            "parameter_count": report.get("model_parameter_count"),
            "smoke_runs": [], "cognitive_runs": [],
        })
        samples = report.get("samples", [])
        speeds = [
            float(sample["generated_tokens_per_second"])
            for sample in samples
            if isinstance(sample, dict)
            and isinstance(sample.get("generated_tokens_per_second"), (int, float))
        ]
        entry["smoke_runs"].append({
            "source": str(path),
            "device": report.get("device"),
            "dtype": report.get("dtype"),
            "tokenizer_id": report.get("tokenizer_id"),
            "tokenizer_revision": report.get("tokenizer_revision"),
            "parameter_count": report.get("model_parameter_count"),
            "load_seconds": report.get("load_seconds"),
            "peak_cuda_memory_bytes": report.get("peak_cuda_memory_bytes"),
            "mean_generated_tokens_per_second": statistics.mean(speeds) if speeds else None,
            "sample_count": len(samples),
        })
        if entry["parameter_count"] is None:
            entry["parameter_count"] = report.get("model_parameter_count")

    for path in cognitive_paths:
        report = _read_json(path)
        if not isinstance(report.get("metrics"), dict):
            continue
        key = _identity(report)
        entry = grouped.setdefault(key, {
            "model_id": key[0], "revision": key[1],
            "parameter_count": report.get("model_parameter_count"),
            "smoke_runs": [], "cognitive_runs": [],
        })
        train_macro = _macro_for_split(report["metrics"], "train")
        ood_macro = _macro_for_split(report["metrics"], "ood")
        entry["cognitive_runs"].append({
            "source": str(path),
            "seed": report.get("seed"),
            "device": report.get("device"),
            "parameter_count": report.get("model_parameter_count"),
            "train_macro_exact_match": train_macro,
            "ood_macro_exact_match": ood_macro,
            "ood_gap": train_macro - ood_macro
            if train_macro is not None and ood_macro is not None else None,
            "metrics": report["metrics"],
        })
        if entry["parameter_count"] is None:
            entry["parameter_count"] = report.get("model_parameter_count")

    models = []
    for key in sorted(grouped):
        entry = grouped[key]
        smoke = entry["smoke_runs"]
        cognitive = entry["cognitive_runs"]
        speeds = [
            run["mean_generated_tokens_per_second"]
            for run in smoke if run["mean_generated_tokens_per_second"] is not None
        ]
        load_times = [
            float(run["load_seconds"])
            for run in smoke if isinstance(run.get("load_seconds"), (int, float))
        ]
        train_scores = [
            run["train_macro_exact_match"]
            for run in cognitive if run["train_macro_exact_match"] is not None
        ]
        ood_scores = [
            run["ood_macro_exact_match"]
            for run in cognitive if run["ood_macro_exact_match"] is not None
        ]
        gaps = [run["ood_gap"] for run in cognitive if run["ood_gap"] is not None]
        models.append({
            **entry,
            "seed_count": len({run["seed"] for run in cognitive if run["seed"] is not None}),
            "mean_tokens_per_second": statistics.mean(speeds) if speeds else None,
            "mean_load_seconds": statistics.mean(load_times) if load_times else None,
            "mean_train_macro_exact_match": statistics.mean(train_scores) if train_scores else None,
            "mean_ood_macro_exact_match": statistics.mean(ood_scores) if ood_scores else None,
            "mean_ood_gap": statistics.mean(gaps) if gaps else None,
        })

    return {
        "schema_version": 1,
        "input_dir": str(input_dir),
        "smoke_report_count": sum(len(item["smoke_runs"]) for item in models),
        "cognitive_report_count": sum(len(item["cognitive_runs"]) for item in models),
        "models": models,
        "interpretation": (
            "Aggregate descriptive results only. Compare identical task suites, seeds, "
            "hardware, dtype, and checkpoint revisions; do not interpret smoke speed or "
            "synthetic exact-match as general intelligence."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("hf-backbone-comparison.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = collect_reports(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "models": len(report["models"]),
        "smoke_reports": report["smoke_report_count"],
        "cognitive_reports": report["cognitive_report_count"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
