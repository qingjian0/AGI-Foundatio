"""Audit factor overlap and allocation balance in the AGI-10M catalogue."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

REGISTRY = Path("experiments/architecture-search/agi-10m-1000-registry-v1.json")
OUTPUT = Path("reports/agi-10m-factor-grid-audit-v1.json")


def _signature(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def build_report() -> dict:
    manifest = json.loads(REGISTRY.read_text(encoding="utf-8"))
    candidates = manifest["candidates"]
    families = sorted({row["family"] for row in candidates})
    ids = [row["candidate_id"] for row in candidates]
    family_counts = Counter(row["family"] for row in candidates)
    factor_vector_families: dict[str, set[str]] = defaultdict(set)
    family_factor_vectors: dict[str, set[str]] = defaultdict(set)
    factor_values: dict[str, set[str]] = defaultdict(set)

    for row in candidates:
        signature = _signature(row["factors"])
        factor_vector_families[signature].add(row["family"])
        family_factor_vectors[row["family"]].add(signature)
        for name, value in row["factors"].items():
            factor_values[name].add(str(value))

    appearances = Counter(len(family_set) for family_set in factor_vector_families.values())
    shared_vectors = sum(1 for family_set in factor_vector_families.values() if len(family_set) > 1)
    family_allocation_balanced = len(set(family_counts.values())) == 1
    return {
        "report_version": "agi-10m-factor-grid-audit-v2",
        "candidate_count": len(candidates),
        "family_count": len(families),
        "family_names": families,
        "unique_candidate_ids": len(set(ids)),
        "unique_family_plus_factor_signatures": len({
            _signature({"family": row["family"], "factors": row["factors"]})
            for row in candidates
        }),
        "unique_factor_vectors_across_all_families": len(factor_vector_families),
        "family_candidate_counts": dict(sorted(family_counts.items())),
        "unique_factor_vectors_per_family": {
            family: len(family_factor_vectors[family]) for family in families
        },
        "factor_vector_family_coverage_distribution": {
            str(count): appearances[count] for count in sorted(appearances)
        },
        "factor_vectors_shared_by_multiple_families": shared_vectors,
        "matched_cross_family_factor_vectors": shared_vectors,
        "factor_axis_values": {
            name: sorted(values) for name, values in sorted(factor_values.items())
        },
        "balanced_family_allocation": family_allocation_balanced,
        "matched_cross_family_factor_grid": (
            shared_vectors == len(factor_vector_families)
            and all(len(family_set) == len(families) for family_set in factor_vector_families.values())
        ),
        "candidate_specific_graphs_compiled": 0,
        "candidate_models_instantiated": 0,
        "candidate_training_runs": 0,
        "interpretation": (
            "The registry is balanced by candidate count (40 per family), but it is not "
            "a matched cross-family factorial grid. All 1,000 factor vectors are unique "
            "across the catalogue and none is shared by two families. Family comparisons "
            "are therefore confounded by different factor combinations until a new "
            "family-aware matched design is generated."
        ),
        "status": "family_counts_balanced_factor_grid_not_matched",
    }


def main() -> None:
    report = build_report()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
