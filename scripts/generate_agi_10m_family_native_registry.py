"""Generate the deterministic v2 family-native AGI-10M candidate registry."""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "experiments/architecture-search/agi-10m-family-native-search-space-v2.json"
REGISTRY_PATH = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"
V1_REGISTRY_PATH = ROOT / "experiments/architecture-search/agi-10m-1000-registry-v1.json"
CONTRACTS_PATH = ROOT / "experiments/architecture-search/agi-10m-family-contracts-v1.json"
FACTOR_SCHEMA_PATH = ROOT / "experiments/architecture-search/agi-10m-family-factor-schema-v1.json"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_registry() -> dict[str, Any]:
    schema = _read_json(SCHEMA_PATH)
    v1_registry = _read_json(V1_REGISTRY_PATH)
    contracts = _read_json(CONTRACTS_PATH)
    factor_schema = _read_json(FACTOR_SCHEMA_PATH)

    family_contracts = {row["family"]: row for row in contracts["families"]}
    factor_contracts = {row["family"]: row for row in factor_schema["families"]}
    family_catalog = {row["family"]: row for row in v1_registry["family_catalog"]}
    schema_families = schema["families"]
    schema_names = {row["family"] for row in schema_families}
    expected_names = set(family_contracts)
    if schema_names != expected_names or schema_names != set(factor_contracts):
        raise ValueError("v2 schema, family contracts, and factor schema must cover the same families")
    if schema_names != set(family_catalog):
        raise ValueError("v2 schema and v1 family catalogue do not match")

    candidates: list[dict[str, Any]] = []
    family_status: list[dict[str, Any]] = []
    for family in schema_families:
        family_name = family["family"]
        contract = family_contracts[family_name]
        factor_contract = factor_contracts[family_name]
        catalog = family_catalog[family_name]
        axes = family["axes"]
        axis_names = [axis["name"] for axis in axes]
        required = set(factor_contract["required_native_axes"])
        if not required.issubset(axis_names):
            missing = sorted(required - set(axis_names))
            raise ValueError(f"{family_name} is missing required axes: {missing}")
        if len(axis_names) != len(set(axis_names)):
            raise ValueError(f"{family_name} has duplicate axes")
        if catalog["candidate_count"] != schema["candidates_per_family"]:
            raise ValueError(f"{family_name} has an unexpected v1 family allocation")

        family_status.append({
            "family": family_name,
            "provenance_type": contract["provenance_type"],
            "readiness_status": contract["readiness_status"],
            "compiler_status": family["compiler_status"],
            "axis_count": len(axes),
        })
        for variant_index in range(1, schema["candidates_per_family"] + 1):
            factors = {
                axis["name"]: axis["values"][
                    ((variant_index - 1) * axis["sampling_stride"] + axis["sampling_offset"])
                    % len(axis["values"])
                ]
                for axis in axes
            }
            for constraint in family["constraints"]:
                if constraint["type"] == "less_than_or_equal":
                    if factors[constraint["left"]] > factors[constraint["right"]]:
                        raise ValueError(f"{family_name} violates {constraint}")
                elif constraint["type"] == "strictly_increasing":
                    values = [factors[key] for key in constraint["keys"]]
                    if not all(left < right for left, right in itertools.pairwise(values)):
                        raise ValueError(f"{family_name} violates {constraint}")
                else:
                    raise ValueError(f"Unsupported generation constraint: {constraint['type']}")

            prefix = family["prefix"]
            candidates.append({
                "candidate_id": f"F10-{prefix}-{variant_index:03d}",
                "family": family_name,
                "provenance_type": contract["provenance_type"],
                "variant_index": variant_index,
                "factors": factors,
                "factor_schema_version": schema["schema_version"],
                "sampling_provenance": {
                    "method": schema["sampling_method"],
                    "seed": schema["random_seed"],
                    "family_index": schema_families.index(family),
                    "variant_index": variant_index,
                },
                "compiler_status": family["compiler_status"],
                "parameter_target": schema["target_trainable_parameters"],
                "parameter_tolerance_pct": schema["parameter_tolerance_pct"],
                "parameter_status": "not_compiled",
                "implementation_status": "schema_generated_only",
                "training_status": "not_run",
                "evidence_status": "unvalidated",
            })

    family_counts = Counter(row["family"] for row in candidates)
    provenance_counts = Counter(row["provenance_type"] for row in candidates)
    if len(candidates) != schema["candidates_per_family"] * len(schema_families):
        raise ValueError("Unexpected total candidate count")
    if set(family_counts.values()) != {schema["candidates_per_family"]}:
        raise ValueError("Family candidate allocation is not balanced")
    if len({row["candidate_id"] for row in candidates}) != len(candidates):
        raise ValueError("Candidate IDs are not unique")
    for family in schema_families:
        rows = [row for row in candidates if row["family"] == family["family"]]
        signatures = {
            json.dumps(row["factors"], sort_keys=True, separators=(",", ":"))
            for row in rows
        }
        if len(signatures) != len(rows):
            raise ValueError(f"{family['family']} contains duplicate factor vectors")

    expected_provenance = {"established": 600, "theoretical": 200, "original": 200}
    if dict(provenance_counts) != expected_provenance:
        raise ValueError(f"Provenance allocation changed: {dict(provenance_counts)}")

    registry = {
        "schema_version": "agi-10m-family-native-candidate-registry-v2",
        "source_registry": schema["source_registry"],
        "family_native_schema": SCHEMA_PATH.relative_to(ROOT).as_posix(),
        "candidate_count": len(candidates),
        "family_count": len(schema_families),
        "candidates_per_family": schema["candidates_per_family"],
        "target_trainable_parameters": schema["target_trainable_parameters"],
        "parameter_tolerance_pct": schema["parameter_tolerance_pct"],
        "provenance_counts": dict(sorted(provenance_counts.items())),
        "candidate_generation": {
            "method": schema["sampling_method"],
            "seed": schema["random_seed"],
            "deterministic": True,
        },
        "family_status": family_status,
        "execution_status": "family_native_specs_generated; candidate_variants_not_compiled_or_trained",
        "candidates": candidates,
    }
    overrides = schema.get("registry_overrides", {})
    if "execution_status" in overrides:
        registry["execution_status"] = overrides["execution_status"]
    family_overrides = overrides.get("family_status", {})
    for row in registry["family_status"]:
        row.update(family_overrides.get(row["family"], {}))
    candidate_overrides = overrides.get("candidates", {})
    for row in registry["candidates"]:
        row.update(candidate_overrides.get(row["candidate_id"], {}))
    return registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the committed v2 registry matches deterministic regeneration.",
    )
    args = parser.parse_args()
    registry = build_registry()
    rendered = json.dumps(registry, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        committed = _read_json(REGISTRY_PATH)
        if committed != registry:
            raise SystemExit("v2 family-native registry is stale; regenerate and commit it")
    else:
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        REGISTRY_PATH.write_text(rendered, encoding="utf-8")
    print(json.dumps({
        "candidate_count": registry["candidate_count"],
        "family_count": registry["family_count"],
        "candidates_per_family": registry["candidates_per_family"],
        "provenance_counts": registry["provenance_counts"],
        "execution_status": registry["execution_status"],
        "mode": "check" if args.check else "write",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
