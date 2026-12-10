"""Static G0 audit for the 100-candidate architecture portfolio."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.generate_architecture_candidates import FAMILIES, validate_candidates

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
IMPLEMENTATION_FIELDS = {
    "layer_count", "model_width", "input_embedding_dim", "output_embedding_dim",
    "normalization", "activation", "residual_policy", "parameter_formula_version",
    "forward_contract", "initialization",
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
        missing_implementation = sorted(IMPLEMENTATION_FIELDS - set(item))
        rows.append({
            "candidate_id": item["candidate_id"],
            "family": family,
            "catalog_schema": "pass" if not missing_factors else "fail",
            "missing_family_factors": missing_factors,
            "implementation_spec": "complete" if not missing_implementation else "incomplete",
            "missing_implementation_fields": missing_implementation,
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
        "exact_parameter_count_verified": 0,
        "g0_disposition": "catalog_valid_but_implementation_specs_incomplete",
        "interpretation": (
            "Catalog validity is not implementation readiness. Candidates cannot enter "
            "parameter-matched G1 until concrete graph dimensions, forward contract, "
            "initialization, and parameter formula are specified and audited."
        ),
        "candidates": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("configs/architecture_search/candidates.v1.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/architecture_search/g0-static-audit.v1.json"))
    args = parser.parse_args()
    report = audit_candidates(json.loads(args.input.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "candidates"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
