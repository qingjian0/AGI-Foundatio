"""Instantiate and audit a static architecture candidate JSONL manifest."""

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

try:
    from scripts.generate_architecture_candidates import FAMILIES, validate_candidates
except ModuleNotFoundError:
    from generate_architecture_candidates import FAMILIES, validate_candidates


REQUIRED_FACTORS: dict[str, set[str]] = {
    "transformer": {"attention", "position", "norm", "width_profile", "depth_profile", "context_profile"},
    "recurrent": {"cell", "state", "width_profile", "depth_profile", "context_profile"},
    "episodic_memory": {"memory", "read", "write", "width_profile", "depth_profile", "context_profile"},
    "hierarchical_memory": {"tiers", "consolidation", "width_profile", "depth_profile", "context_profile"},
    "retrieval_augmented": {"index", "retriever", "fusion", "width_profile", "depth_profile", "context_profile"},
    "state_space": {"ssm", "scan", "width_profile", "depth_profile", "context_profile"},
    "iterative_reasoning": {"refinement", "halting", "width_profile", "depth_profile", "context_profile"},
    "dynamic_compute": {"gate", "policy", "width_profile", "depth_profile", "context_profile"},
    "mixture_of_experts": {"router", "experts", "balance", "width_profile", "depth_profile", "context_profile"},
    "hybrid": {"combination", "interface", "width_profile", "depth_profile", "context_profile"},
}
GLOBAL_IMPLEMENTATION_FIELDS = {
    "input_embedding_dim", "output_embedding_dim", "parameter_formula_version",
    "forward_contract", "initialization", "parameter_count",
}
FAMILY_IMPLEMENTATION_FIELDS: dict[str, set[str]] = {
    "transformer": {"num_layers", "hidden_size", "num_heads", "ffn_size", "attention_window", "positional_encoding", "norm_type", "activation", "residual_policy"},
    "recurrent": {"cell_type", "hidden_size", "num_layers", "state_size", "input_projection", "output_projection"},
    "episodic_memory": {"controller_hidden_size", "memory_slots", "key_dim", "value_dim", "read_top_k", "read_similarity", "write_policy"},
    "hierarchical_memory": {"controller_hidden_size", "working_memory_slots", "episodic_memory_slots", "long_term_memory_slots", "retrieval_top_k", "consolidation_policy"},
    "retrieval_augmented": {"embedding_dim", "index_type", "retriever_architecture", "retrieval_top_k", "fusion_layers", "fusion_dim"},
    "state_space": {"num_layers", "hidden_size", "state_dim", "expansion_factor", "conv_kernel", "dt_rank", "scan_algorithm"},
    "iterative_reasoning": {"latent_dim", "refinement_steps", "max_steps", "halting_threshold", "update_cell", "shared_weights"},
    "dynamic_compute": {"hidden_size", "min_depth", "max_depth", "gate_hidden_size", "exit_threshold", "routing_policy"},
    "mixture_of_experts": {"hidden_size", "num_experts", "top_k", "expert_hidden_size", "router_dim", "capacity_factor", "load_balance_loss"},
    "hybrid": {"component_specs", "interface_dim", "fusion_type", "component_order", "state_handoff_contract"},
}


def audit_candidates(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Check catalog integrity and concrete implementation-spec completeness."""
    validate_candidates(candidates)
    family_counts = Counter(item["family"] for item in candidates)
    expected_counts = {family: count for family, count, _ in FAMILIES}
    rows = []
    for item in candidates:
        family = item["family"]
        factors = item.get("factors", {})
        missing_factors = sorted(REQUIRED_FACTORS[family] - set(factors))
        required_implementation = GLOBAL_IMPLEMENTATION_FIELDS | FAMILY_IMPLEMENTATION_FIELDS[family]
        missing_implementation = sorted(required_implementation - set(item))
        rows.append({
            "candidate_id": item["candidate_id"],
            "family": family,
            "catalog_schema": "pass" if not missing_factors else "fail",
            "missing_family_factors": missing_factors,
            "implementation_spec": "complete" if not missing_implementation else "incomplete",
            "missing_implementation_fields": missing_implementation,
            "required_implementation_field_count": len(required_implementation),
            "parameter_audit": "blocked" if missing_implementation else "requires_graph_count",
            "lifecycle_status": item.get("lifecycle_status"),
        })
    schema_pass = sum(row["catalog_schema"] == "pass" for row in rows)
    spec_complete = sum(row["implementation_spec"] == "complete" for row in rows)
    return {
        "audit_version": "g0-static-v1",
        "candidate_count": len(candidates),
        "catalog_integrity": "pass",
        "family_counts": dict(sorted(family_counts.items())),
        "expected_family_counts": dict(sorted(expected_counts.items())),
        "family_allocation_match": dict(family_counts) == expected_counts,
        "catalog_schema_pass": schema_pass,
        "implementation_spec_complete": spec_complete,
        "implementation_spec_incomplete": len(rows) - spec_complete,
        "family_spec_gaps": {
            family: sorted(FAMILY_IMPLEMENTATION_FIELDS[family] - set().union(
                *(set(item) for item in candidates if item["family"] == family)
            ))
            for family, _, _ in FAMILIES
        },
        "exact_parameter_count_verified": 0,
        "g0_disposition": "catalog_valid_but_implementation_specs_incomplete",
        "interpretation": (
            "Catalog validity is not implementation readiness. Candidates cannot enter "
            "parameter-matched G1 until concrete graph dimensions, forward contract, "
            "initialization, and parameter formula are specified and audited."
        ),
        "candidates": rows,
    }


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
        except (KeyError, TypeError, ValueError, RuntimeError, NotImplementedError) as exc:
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
    parser.add_argument("--summary", type=Path, help="Required for real-model JSONL audits")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.input.suffix == ".json" and args.summary is None:
        report = audit_candidates(json.loads(args.input.read_text(encoding="utf-8")))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return
    if not args.summary:
        parser.error("--summary is required for a JSONL manifest")
    summary = audit_manifest(args.input, args.output, args.summary, args.start, args.limit)
    print(f"status={summary['status']} audited={summary['audited_candidate_count']} "
          f"passed={summary['passed_candidate_count']} formula_mismatches={summary['formula_mismatch_count']} "
          f"out_of_window={summary['outside_target_window_count']} "
          f"errors={summary['construction_error_count']} max_rss_mib={summary['max_rss_mib']}")
    if summary["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
