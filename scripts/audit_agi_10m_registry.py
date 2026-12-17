"""Audit the AGI-10M 1,000-candidate registry against executable code coverage."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REGISTRY = Path("experiments/architecture-search/agi-10m-1000-registry-v1.json")
OUTPUT = Path("reports/agi-10m-stage1-coverage-v1.json")

# These are reference prototypes for two families, not 80 separately implemented variants.
REFERENCE_PROTOTYPES = {
    "recurrent": "Recurrent10M",
    "transformer": "Transformer10M",
    "memory_augmented": "EpisodicMemory10M",
}


def build_report() -> dict:
    manifest = json.loads(REGISTRY.read_text(encoding="utf-8"))
    candidates = manifest["candidates"]
    ids = [row["candidate_id"] for row in candidates]
    signatures = [
        json.dumps([row["family"], row["factors"]], sort_keys=True, separators=(",", ":"))
        for row in candidates
    ]
    family_counts = Counter(row["family"] for row in candidates)
    provenance_counts = Counter(row["provenance_type"] for row in candidates)
    prototype_families = sorted(set(family_counts) & set(REFERENCE_PROTOTYPES))
    reference_coverage = sum(family_counts[family] for family in prototype_families)
    return {
        "report_version": "agi-10m-stage1-coverage-v1",
        "candidate_count": len(candidates),
        "unique_candidate_ids": len(set(ids)),
        "unique_runtime_signatures": len(set(signatures)),
        "family_count": len(family_counts),
        "family_counts": dict(sorted(family_counts.items())),
        "provenance_counts": dict(sorted(provenance_counts.items())),
        "target_trainable_parameters": 10_000_000,
        "reference_prototype_count": len(prototype_families),
        "reference_prototypes": {family: REFERENCE_PROTOTYPES[family] for family in prototype_families},
        "candidate_variants_individually_implemented": 0,
        "candidate_variants_pending": len(candidates),
        "candidate_families_with_reference_prototype": prototype_families,
        "candidate_count_in_reference_prototype_families": reference_coverage,
        "families_without_reference_prototype": sorted(set(family_counts) - set(prototype_families)),
        "status": "registry_audited_three_exact_10m_reference_prototypes; all_1000_variants_pending_compilation",
        "training_status": "not_run",
        "interpretation": (
            "Three exact-10M reference prototypes exist for Transformer, recurrent, and episodic-memory "
            "families. They do not implement the 40 factor variants in any reference family. "
            "All 1,000 registry variants still require candidate-specific compilation, "
            "runtime-factor fidelity tests, and training."
        ),
    }


def main() -> None:
    report = build_report()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
