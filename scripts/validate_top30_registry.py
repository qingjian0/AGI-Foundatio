"""Validate the canonical G3 Top-30 architecture registry."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_INPUT = Path("experiments/architecture-search/top30-unified-registry-v1.json")
EXPECTED_FAMILY_COUNTS = {
    "episodic_memory": 16,
    "hierarchical_memory": 11,
    "transformer": 3,
}
METRICS = (
    "macro_ood_em_pct",
    "delayed_retrieval_ood_em_pct",
    "composition_ood_em_pct",
    "causal_intervention_ood_em_pct",
    "grid_planning_ood_em_pct",
    "selective_unknown_ood_em_pct",
)
LIFECYCLE_FIELDS = (
    "g3_screen",
    "mechanism_deep_dive",
    "fusion_training",
    "natural_language_validation",
)


def validate_registry(registry: dict[str, Any]) -> dict[str, Any]:
    """Check registry identity, source protocol, rank integrity, and metric bounds."""
    if registry.get("schema_version") != "top30-unified-architecture-registry-v1":
        raise ValueError("unsupported Top-30 registry schema_version")

    source = registry.get("generated_from")
    if not isinstance(source, dict):
        raise ValueError("generated_from must be an object")  # noqa: TRY004 - preserve validation API
    if source.get("candidate_count_screened") != 200:
        raise ValueError("source must document the 200-candidate G3 screen")
    protocol = source.get("g3_protocol")
    if not isinstance(protocol, dict):
        raise ValueError("generated_from.g3_protocol must be an object")  # noqa: TRY004 - preserve validation API
    if protocol.get("seeds") != [17, 29, 43, 71, 101]:
        raise ValueError("G3 seed protocol mismatch")
    expected_tasks = {
        "delayed_retrieval",
        "compositional_rules",
        "causal_intervention",
        "grid_planning",
        "selective_unknown",
    }
    if set(protocol.get("tasks", [])) != expected_tasks:
        raise ValueError("G3 task coverage mismatch")
    if protocol.get("steps") != 1000 or protocol.get("batch_size") != 8:
        raise ValueError("G3 optimization protocol mismatch")

    candidates = registry.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 30:
        raise ValueError("registry must contain exactly 30 candidates")
    if registry.get("top30_count") != 30:
        raise ValueError("top30_count must equal 30")

    ids = [row.get("candidate_id") for row in candidates]
    if any(not isinstance(candidate_id, str) or not candidate_id for candidate_id in ids):
        raise ValueError("every candidate must have a non-empty candidate_id")
    if len(set(ids)) != 30:
        raise ValueError("candidate_id values must be unique")

    observed_families: dict[str, int] = {}
    previous_macro = math.inf
    for expected_rank, row in enumerate(candidates, start=1):
        if row.get("rank") != expected_rank:
            raise ValueError(f"rank sequence mismatch at position {expected_rank}")
        family = row.get("family")
        if not isinstance(family, str) or not family:
            raise ValueError(f"{row['candidate_id']} has no family")
        observed_families[family] = observed_families.get(family, 0) + 1

        factors = row.get("factors")
        if not isinstance(factors, dict):
            raise ValueError(f"{row['candidate_id']} factors must be an object")  # noqa: TRY004 - preserve validation API
        for key in ("width_profile", "depth_profile", "context_profile"):
            if key not in factors:
                raise ValueError(f"{row['candidate_id']} missing factor: {key}")

        metrics = row.get("g3_v1_1")
        if not isinstance(metrics, dict):
            raise ValueError(f"{row['candidate_id']} g3_v1_1 must be an object")  # noqa: TRY004 - preserve validation API
        for metric in METRICS:
            value = metrics.get(metric)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{row['candidate_id']} metric {metric} must be numeric")  # noqa: TRY004 - preserve validation API
            if not math.isfinite(value) or not 0.0 <= value <= 100.0:
                raise ValueError(f"{row['candidate_id']} metric {metric} is outside [0, 100]")
        seed_sd = metrics.get("seed_sd")
        if not isinstance(seed_sd, (int, float)) or isinstance(seed_sd, bool):
            raise ValueError(f"{row['candidate_id']} seed_sd must be numeric")  # noqa: TRY004 - preserve validation API
        if not math.isfinite(seed_sd) or seed_sd < 0:
            raise ValueError(f"{row['candidate_id']} seed_sd must be finite and non-negative")

        macro = metrics["macro_ood_em_pct"]
        if macro > previous_macro:
            raise ValueError("candidates must be ordered by non-increasing macro OOD EM")
        previous_macro = macro
        if metrics["delayed_retrieval_ood_em_pct"] != 0:
            raise ValueError("G3 v1.1 Top-30 delayed-retrieval OOD EM must remain 0%")

        lifecycle = row.get("lifecycle")
        if not isinstance(lifecycle, dict):
            raise ValueError(f"{row['candidate_id']} lifecycle must be an object")  # noqa: TRY004 - preserve validation API
        missing = [field for field in LIFECYCLE_FIELDS if field not in lifecycle]
        if missing:
            raise ValueError(f"{row['candidate_id']} missing lifecycle fields: {missing}")
        if lifecycle["g3_screen"] != "completed":
            raise ValueError(f"{row['candidate_id']} G3 screen must be completed")

    if observed_families != EXPECTED_FAMILY_COUNTS:
        raise ValueError(
            f"family counts mismatch: expected {EXPECTED_FAMILY_COUNTS}, "
            f"observed {observed_families}"
        )
    if registry.get("family_counts") != observed_families:
        raise ValueError("declared family_counts do not match candidate rows")

    return {
        "status": "PASS",
        "candidate_count": len(candidates),
        "family_counts": dict(sorted(observed_families.items())),
        "rank_order": "non_increasing_macro_ood_em",
        "g3_screen": "completed_for_all_30",
        "deep_dive_and_fusion": "tracked_as_separate_gates",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    registry = json.loads(args.input.read_text(encoding="utf-8"))
    summary = validate_registry(registry)
    rendered = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
