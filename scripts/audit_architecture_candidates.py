"""Instantiate and audit a static architecture candidate JSONL manifest."""
from __future__ import annotations

import argparse
import gc
import json
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agi_ai.architecture_models import build_architecture_model
from agi_ai.architecture_search import audit_torch_model




def audit_candidate(candidate: dict[str, Any], target: int, tolerance_pct: float) -> dict[str, Any]:
    started = time.perf_counter()
    model = build_architecture_model(candidate["config"])
    report = audit_torch_model(model, candidate_id=str(candidate["candidate_id"]))
    actual = int(report["trainable_parameters"])
    estimated = int(candidate["estimated_trainable_parameters"])
    lower = int(target * (1 - tolerance_pct / 100))
    upper = int(target * (1 + tolerance_pct / 100))
    formula_match = actual == estimated
    in_window = lower <= actual <= upper
    result = {
        "candidate_id": candidate["candidate_id"],
        "family": candidate["family"],
        "config_fingerprint": candidate["config_fingerprint"],
        "estimated_trainable_parameters": estimated,
        "actual_trainable_parameters": actual,
        "estimate_delta_parameters": actual - estimated,
        "estimate_delta_pct": (actual - estimated) / estimated * 100 if estimated else None,
        "target_delta_pct": (actual - target) / target * 100,
        "unique_tensor_count": report["unique_tensor_count"],
        "tied_parameter_alias_count": len(report["tied_parameter_aliases"]),
        "formula_match": formula_match,
        "within_target_window": in_window,
        "build_and_audit_seconds": round(time.perf_counter() - started, 6),
        "status": "passed" if formula_match and in_window else "failed",
    }
    del model, report
    return result



def audit_manifest(input_path: Path, output_path: Path, summary_path: Path,
                   start: int = 0, limit: int | None = None) -> dict[str, Any]:
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    source_summary = input_path.with_name("summary.json")
    if not source_summary.exists():
        raise FileNotFoundError(f"candidate summary not found: {source_summary}")
    manifest = json.loads(source_summary.read_text(encoding="utf-8"))
    target = int(manifest["target_parameters"])
    tolerance_pct = float(manifest["tolerance_pct"])
    if start < 0 or (limit is not None and limit <= 0):
        raise ValueError("start must be non-negative and limit must be positive")
    selected = rows[start:] if limit is None else rows[start:start + limit]
    if not selected:
        raise ValueError("candidate selection is empty")
    torch.set_num_threads(1)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for index, candidate in enumerate(selected, start=start):
        try:
            results.append(audit_candidate(candidate, target, tolerance_pct))
        except (KeyError, TypeError, ValueError, RuntimeError, NotImplementedError) as exc:  # noqa: BLE001 - isolate candidate-specific build/audit failures
            failures.append({"candidate_id": str(candidate.get("candidate_id", f"row-{index}")),
                             "error": f"{type(exc).__name__}: {exc}"})
        finally:
            gc.collect()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, sort_keys=True) + "\n")
    passed = sum(row["status"] == "passed" for row in results)
    mismatches = sum(not row["formula_match"] for row in results)
    outside = sum(not row["within_target_window"] for row in results)
    family_counts = Counter(row["family"] for row in results)
    summary = {
        "schema_version": "agi100m-instantiated-candidate-audit-1.0",
        "input_candidate_count": len(rows), "start_index": start,
        "processed_candidate_count": len(selected), "audited_candidate_count": len(results),
        "passed_candidate_count": passed,
        "failed_candidate_count": len(results) - passed + len(failures),
        "construction_error_count": len(failures), "formula_mismatch_count": mismatches,
        "outside_target_window_count": outside, "target_parameters": target,
        "tolerance_pct": tolerance_pct, "family_counts": dict(sorted(family_counts.items())),
        "construction_errors": failures,
        "status": "passed" if passed == len(selected) and not failures else "failed",
        "measurement_kind": "instantiated_unique_trainable_parameter_tensors",
        "memory_note": "Models are instantiated and released sequentially; no training is performed.",
        "max_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    return summary



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    summary = audit_manifest(args.input, args.output, args.summary, args.start, args.limit)
    print(f"status={summary['status']} audited={summary['audited_candidate_count']} "
          f"passed={summary['passed_candidate_count']} formula_mismatches={summary['formula_mismatch_count']} "
          f"out_of_window={summary['outside_target_window_count']} "
          f"errors={summary['construction_error_count']} max_rss_mib={summary['max_rss_mib']}")
    if summary["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
