"""Audit family-specific factor applicability and missing native axes."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

REGISTRY = Path("experiments/architecture-search/agi-10m-1000-registry-v1.json")
SCHEMA = Path("experiments/architecture-search/agi-10m-family-factor-schema-v1.json")
OUTPUT = Path("reports/agi-10m-factor-applicability-v1.json")


def build_report() -> dict:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    candidates = registry["candidates"]
    specs = {row["family"]: row for row in schema["families"]}
    counts = Counter(row["family"] for row in candidates)
    if set(counts) != set(specs):
        raise ValueError("family schema and candidate registry do not match")

    generic_ignored = Counter()
    missing_native = Counter()
    candidates_with_ignored = Counter()
    candidates_missing_native = Counter()
    family_rows = []
    for family, spec in sorted(specs.items()):
        rows = [row for row in candidates if row["family"] == family]
        applicable = set(spec["applicable_generic_factors"])
        optional = set(spec["optional_generic_factors"])
        allowed = applicable | optional
        required_native = set(spec["required_native_axes"])
        ignored_count = 0
        missing_count = 0
        for candidate in rows:
            factors = candidate["factors"]
            ignored = set(factors) - allowed
            missing = required_native - set(factors)
            ignored_count += len(ignored)
            missing_count += len(missing)
            generic_ignored.update(ignored)
            missing_native.update(missing)
            if ignored:
                candidates_with_ignored[family] += 1
            if missing:
                candidates_missing_native[family] += 1
        family_rows.append({
            "family": family,
            "candidate_count": len(rows),
            "applicable_generic_factors": sorted(applicable),
            "optional_generic_factors": sorted(optional),
            "required_native_axes": sorted(required_native),
            "ignored_generic_factor_slots": ignored_count,
            "missing_native_axis_slots": missing_count,
            "candidates_with_ignored_generic_factors": sum(
                1 for row in rows if set(row["factors"]) - allowed
            ),
            "candidates_missing_native_axes": sum(
                1 for row in rows if required_native - set(row["factors"])
            ),
            "status": "schema_only_not_compiled",
        })

    total_slots = sum(len(row["factors"]) for row in candidates)
    ignored_slots = sum(generic_ignored.values())
    missing_slots = sum(missing_native.values())
    return {
        "report_version": "agi-10m-factor-applicability-v1",
        "candidate_count": len(candidates),
        "family_count": len(specs),
        "generic_factor_keys": schema["factor_contract"]["current_generic_keys"],
        "total_existing_factor_slots": total_slots,
        "ignored_generic_factor_slots": ignored_slots,
        "ignored_generic_factor_slot_ratio": round(ignored_slots / total_slots, 6),
        "candidates_with_at_least_one_ignored_generic_factor": sum(candidates_with_ignored.values()),
        "missing_native_axis_slots": missing_slots,
        "missing_native_axis_keys": dict(sorted(missing_native.items())),
        "families_with_candidate_level_ignored_factors": sum(
            value > 0 for value in candidates_with_ignored.values()
        ),
        "families_with_missing_native_axes": sum(
            row["missing_native_axis_slots"] > 0 for row in family_rows
        ),
        "families": family_rows,
        "compiler_gate": (
            "Do not compile a candidate until all required native axes are specified. "
            "Ignore or reject generic factor values outside that family's applicable "
            "and optional factor sets; never silently reinterpret them."
        ),
        "candidate_variants_compiled": 0,
        "candidate_models_instantiated": 0,
        "candidate_training_runs": 0,
        "status": "family_factor_schema_defined_existing_registry_requires_native_axis_migration",
    }


def main() -> None:
    report = build_report()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
