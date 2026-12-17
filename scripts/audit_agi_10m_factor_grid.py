"""Audit the 1,000-candidate catalogue as a cross-family factorial design."""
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
    factor_signatures = [_signature(row["factors"]) for row in candidates]
    per_family: dict[str, set[str]] = defaultdict(set)
    per_factor: dict[str, set[str]] = defaultdict(set)
    factor_values: dict[str, set[str]] = defaultdict(set)

    for row, signature in zip(candidates, factor_signatures):
        per_family[row["family"]].add(signature)
        per_factor[signature].add(row["family"])
        for name, value in row["factors"].items():
            factor_values[name].add(str(value))

    template_family_counts = Counter(len(value) for value in per_factor.values())
    family_template_counts = {family: len(per_family[family]) for family in families}
    complete_grid = (
        len(candidates) == len(families) * len(per_factor)
        and all(len(per_factor[sig]) == len(families) for sig in per_factor)
        and all(count == len(per_factor) for count in family_template_counts.values())
    )
    return {
        "report_version": "agi-10m-factor-grid-audit-v1",
        "candidate_count": len(candidates),
        "family_count": len(families),
        "family_names": families,
        "unique_candidate_ids": len(set(ids)),
        "unique_family_plus_factor_signatures": len(set(
            _signature({"family": row["family"], "factors": row["factors"]})
            for row in candidates
        )),
        "unique_factor_templates_across_families": len(per_factor),
        "expected_factor_templates_per_family": len(per_factor),
        "families_with_template_counts": family_template_counts,
        "families_per_factor_template_distribution": {
            str(count): sum(1 for value in per_factor.values() if len(value) == count)
            for count in sorted(template_family_counts)
        },
        "factor_axis_values": {
            name: sorted(values) for name, values in sorted(factor_values.items())
        },
        "balanced_cross_family_factor_grid": complete_grid,
        "candidate_specific_graphs_compiled": 0,
        "candidate_models_instantiated": 0,
        "candidate_training_runs": 0,
        "interpretation": (
            "The catalogue is a 25-family by 40-template cross-family design. "
            "Each of the 40 factor vectors appears once in every family. "
            "This is useful for matched family comparisons, but a shared factor "
            "vector is not a family-specific mechanism implementation. Each family "
            "still needs its own mechanism-preserving graph builder and runtime audit."
        ),
        "status": "factor_grid_audited_not_compiled",
    }


def main() -> None:
    report = build_report()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
