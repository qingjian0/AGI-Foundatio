"""Audit family-native implementation readiness for the AGI-10M registry."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REGISTRY = Path("experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json")
CONTRACTS = Path("experiments/architecture-search/agi-10m-family-contracts-v1.json")
OUTPUT = Path("reports/agi-10m-family-readiness-v1.json")

VALID_STATUSES = {
    "exact_10m_reference_prototype",
    "legacy_module_available_requires_10m_adapter",
    "component_available_family_wrapper_required",
    "family_native_compiler_runtime_validated",
    "native_module_required",
    "theory_specification_required",
    "original_hypothesis_specification_required",
}


def build_report() -> dict:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    contract = json.loads(CONTRACTS.read_text(encoding="utf-8"))
    candidates = registry["candidates"]
    families = contract["families"]
    contract_by_family = {row["family"]: row for row in families}
    candidate_counts = Counter(row["family"] for row in candidates)
    provenance = Counter(row["provenance_type"] for row in candidates)

    registry_families = set(candidate_counts)
    contract_families = set(contract_by_family)
    if registry_families != contract_families:
        raise ValueError(
            f"family contract mismatch: missing={sorted(registry_families - contract_families)}, "
            f"unexpected={sorted(contract_families - registry_families)}"
        )
    if any(row["readiness_status"] not in VALID_STATUSES for row in families):
        raise ValueError("unknown readiness status")
    for row in families:
        expected_provenance = row["provenance_type"]
        if any(
            candidate["provenance_type"] != expected_provenance
            for candidate in candidates
            if candidate["family"] == row["family"]
        ):
            raise ValueError(f"provenance mismatch for {row['family']}")
        if not row["core_mechanism"] or not row["semantic_boundary"] or not row["next_gate"]:
            raise ValueError(f"incomplete mechanism contract for {row['family']}")

    status_counts = Counter(row["readiness_status"] for row in families)
    candidate_implementation_counts = dict(sorted(Counter(
        row.get("implementation_status", "unknown") for row in candidates
    ).items()))
    candidate_parameter_status_counts = dict(sorted(Counter(
        row.get("parameter_status", "unknown") for row in candidates
    ).items()))
    reference_families = sorted(
        row["family"]
        for row in families
        if row["readiness_status"] == "exact_10m_reference_prototype"
    )
    legacy_families = sorted(
        row["family"]
        for row in families
        if row["readiness_status"] == "legacy_module_available_requires_10m_adapter"
    )
    compiled = [
        row for row in candidates
        if row.get("parameter_status") == "formula_matches_instantiated_parameter_count"
    ]
    instantiated = [
        row for row in candidates
        if row.get("implementation_status")
        in {"runtime_smoke_passed", "extended_runtime_validation_passed"}
    ]
    runtime_validated = [
        row for row in candidates
        if row.get("evidence_status")
        in {"runtime_smoke_passed_no_training", "extended_runtime_validation_passed_no_training"}
    ]
    training_runs = [
        row for row in candidates
        if row.get("training_status") not in {None, "not_run"}
    ]
    family_compilers = {
        row["family"]: row.get("compiler_status")
        for row in registry.get("family_status", [])
        if row.get("compiler_status")
        and row.get("compiler_status") not in {"component_available_wrapper_pending"}
    }
    return {
        "report_version": "agi-10m-family-readiness-v2",
        "candidate_count": len(candidates),
        "family_count": len(families),
        "family_candidate_counts": dict(sorted(candidate_counts.items())),
        "registry_provenance_counts": dict(sorted(provenance.items())),
        "family_readiness_counts": dict(sorted(status_counts.items())),
        "candidate_implementation_counts": candidate_implementation_counts,\n        "candidate_parameter_status_counts": candidate_parameter_status_counts,
        "families_with_exact_10m_reference_prototype": reference_families,
        "families_with_legacy_module_but_no_10m_adapter": legacy_families,
        "family_compiler_status": family_compilers,
        "candidate_variants_compiled": len(compiled),
        "candidate_models_instantiated": len(instantiated),
        "candidate_variants_runtime_validated": len(runtime_validated),
        "candidate_training_runs": len(training_runs),
        "principle": (
            "A family-level reference module is not candidate-level implementation. "
            "Only exact family-native mechanisms count; unsupported factor semantics "
            "must fail closed rather than silently substitute a different architecture."
        ),
        "status": (
            "selected_candidate_compilers_runtime_validated_formal_training_not_run"
            if len(runtime_validated) else "family_contracts_audited_candidate_compilation_not_started"
        ),
    }


def main() -> None:
    report = build_report()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
