"""Generate 100 V1-schema-compatible architecture candidates beyond V1."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any
try:
    from scripts.generate_architecture_candidates import FAMILIES, _BACKBONE, _VARIANTS, generate_candidates, validate_candidates
except ModuleNotFoundError:  # Direct script execution places scripts/ on sys.path.
    from generate_architecture_candidates import FAMILIES, _BACKBONE, _VARIANTS, generate_candidates, validate_candidates

CATALOG_VERSION = "arch-search-v2"
PROFILES = tuple((w,d,c) for c in ("short","long") for d in ("shallow","medium","deep") for w in ("narrow","medium","wide"))

def generate_candidates_v2(seed: int = 20261211) -> list[dict[str, Any]]:
    v1 = generate_candidates()
    occupied = {(x["family"], json.dumps(x["factors"], sort_keys=True)) for x in v1}
    rows: list[dict[str, Any]] = []
    for family, _, hypothesis in FAMILIES:
        selected = 0
        for variant in _VARIANTS[family]:
            for width, depth, context in PROFILES:
                factors = dict(variant)
                factors.update({"width_profile": width, "depth_profile": depth, "context_profile": context})
                signature = (family, json.dumps(factors, sort_keys=True))
                if signature in occupied:
                    continue
                rows.append({
                    "candidate_id": f"V2-{len(rows)+1:03d}",
                    "catalog_version": CATALOG_VERSION,
                    "seed": seed,
                    "family": family,
                    "backbone": _BACKBONE[family],
                    "factors": factors,
                    "hypothesis": hypothesis,
                    "parameter_target": 129_600,
                    "parameter_status": "requires_implementation_audit",
                    "lifecycle_status": "blueprint_only",
                    "compatibility": "valid_blueprint",
                })
                occupied.add(signature)
                selected += 1
                if selected == 10:
                    break
            if selected == 10:
                break
        if selected != 10:
            raise ValueError(f"could not create 10 distinct V2 candidates for {family}: {selected}")
    validate_candidates(rows)
    if len({x["candidate_id"] for x in rows}) != 100:
        raise ValueError("V2 IDs must be unique")
    return rows

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", type=Path, default=Path("experiments/architecture-search/v2-candidates-100.json"))
    args = parser.parse_args()
    candidates = generate_candidates_v2(args.seed)
    manifest = {
        "schema_version": "architecture-search-v2-manifest-v2",
        "catalog_version": CATALOG_VERSION,
        "candidate_count": len(candidates),
        "candidate_ids": [x["candidate_id"] for x in candidates],
        "family_allocation": {f: sum(x["family"] == f for x in candidates) for f,_,_ in FAMILIES},
        "seed_plan": [17,29,43],
        "training_steps": 1000,
        "parameter_target": 129600,
        "selection_policy": "multi_objective_pareto",
        "execution_status": "blueprints_only_not_compiled_or_trained",
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate_count": len(candidates), "catalog": CATALOG_VERSION, "output": str(args.output)}))

if __name__ == "__main__":
    main()
