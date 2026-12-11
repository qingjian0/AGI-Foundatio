"""Generate V2 candidates with distinct compiled runtime graphs, not profile-only duplicates."""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Any

try:
    from scripts.generate_architecture_candidates import (
        _BACKBONE,
        FAMILIES,
        generate_candidates,
        validate_candidates,
    )
except ModuleNotFoundError:  # Direct script execution places scripts/ on sys.path.
    from generate_architecture_candidates import (
        _BACKBONE,
        FAMILIES,
        generate_candidates,
        validate_candidates,
    )

CATALOG_VERSION = "arch-search-v2"
PROFILES = tuple(
    (width, depth, context)
    for context in ("short", "long")
    for depth in ("shallow", "medium", "deep")
    for width in ("narrow", "medium", "wide")
)


def _variants() -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {}
    transformer = []
    for attention in ("full", "local", "chunked"):
        for position in ("rope", "relative", "alibi"):
            for norm in ("rms", "layer"):
                transformer.append({"attention": attention, "position": position, "norm": norm})
    for position in ("rope", "relative"):
        for norm in ("rms", "layer"):
            transformer.append({"attention": "linear", "position": position, "norm": norm})
    rows["transformer"] = transformer

    rows["recurrent"] = [
        {"cell": cell, "state": state}
        for cell, state in product(("simple_rnn", "gru", "lstm"), ("single", "multi_scale"))
    ]
    rows["episodic_memory"] = [
        {"memory": memory, "read": read, "write": write}
        for memory, read, write in product(
            ("fifo", "ring", "key_value"),
            ("content", "cosine", "top_k"),
            ("append", "gated"),
        )
    ]
    rows["hierarchical_memory"] = [
        {"tiers": tiers, "consolidation": consolidation}
        for tiers, consolidation in product(
            ("working_episodic", "working_episodic_long"),
            ("none", "periodic", "gated"),
        )
    ]
    retrieval = []
    for index, retriever, fusion in product(
        ("dense", "sparse", "hybrid"),
        ("learned", "hybrid"),
        ("cross_attention", "gated"),
    ):
        retrieval.append({"index": index, "retriever": retriever, "fusion": fusion})
    for fusion in ("cross_attention", "gated"):
        retrieval.append({"index": "sparse", "retriever": "bm25", "fusion": fusion})
    rows["retrieval_augmented"] = retrieval

    rows["state_space"] = [
        {"ssm": ssm, "scan": scan}
        for ssm, scan in product(
            ("selective", "diagonal", "gated"),
            ("sequential", "parallel", "chunked"),
        )
    ]
    rows["iterative_reasoning"] = [
        {"refinement": refinement, "halting": halting}
        for refinement, halting in product(
            ("latent_recurrent", "scratchpad"), ("fixed", "adaptive")
        )
    ]
    rows["dynamic_compute"] = [
        {"gate": "update", "policy": "adaptive_depth"},
        {"gate": "update", "policy": "fixed_depth"},
        {"gate": "retain_write", "policy": "fixed_depth"},
        {"gate": "early_exit", "policy": "adaptive_depth"},
        {"gate": "token_router", "policy": "adaptive_depth"},
    ]
    rows["mixture_of_experts"] = [
        {"router": router, "experts": experts, "balance": balance}
        for router, experts, balance in product(
            ("top_1", "top_2"), (4, 8), ("aux_loss", "expert_choice")
        )
    ]
    combinations = (
        "transformer_plus_episodic",
        "transformer_plus_gru",
        "ssm_plus_retrieval",
        "transformer_plus_gated_memory",
        "transformer_plus_iterative_reasoner",
        "gru_plus_hierarchical_memory",
    )
    interfaces = (
        "cross_attention",
        "segment_state",
        "retrieval_fusion",
        "gated_read_write",
        "latent_loop",
        "multi_tier_read",
    )
    rows["hybrid"] = [
        {"combination": combination, "interface": interface}
        for combination, interface in product(combinations, interfaces)
    ]
    return rows


V2_VARIANTS = _variants()


def _runtime_signature(family: str, factors: dict[str, Any]) -> str:
    """Exclude width prior where it does not alter runtime; retain memory-capacity class."""
    normalized = {key: value for key, value in factors.items() if key != "width_profile"}
    memory_capacity_sensitive = family in {"episodic_memory", "hierarchical_memory"} or (
        family == "hybrid"
        and factors.get("combination")
        in {"transformer_plus_episodic", "transformer_plus_gated_memory"}
    )
    if memory_capacity_sensitive:
        normalized["memory_capacity_class"] = (
            "narrow" if factors["width_profile"] == "narrow" else "standard"
        )
    return family + "|" + json.dumps(normalized, sort_keys=True)


def generate_candidates_v2(seed: int = 20261211) -> list[dict[str, Any]]:
    """Generate 100 candidates whose runtime signatures are new relative to V1."""
    v1 = generate_candidates()
    occupied = {_runtime_signature(row["family"], row["factors"]) for row in v1}
    rows: list[dict[str, Any]] = []
    for family, _, hypothesis in FAMILIES:
        selected = 0
        variants = V2_VARIANTS[family]
        variant_order = list(range(len(variants)))
        rotation = seed % len(variants)
        variant_order = variant_order[rotation:] + variant_order[:rotation]
        profile_order = list(range(len(PROFILES)))
        profile_rotation = seed % len(PROFILES)
        profile_order = profile_order[profile_rotation:] + profile_order[:profile_rotation]
        for variant_index in variant_order:
            for profile_index in profile_order:
                width, depth, context = PROFILES[profile_index]
                factors = dict(variants[variant_index])
                factors.update({
                    "width_profile": width,
                    "depth_profile": depth,
                    "context_profile": context,
                })
                signature = _runtime_signature(family, factors)
                if signature in occupied:
                    continue
                rows.append({
                    "candidate_id": f"V2-{len(rows) + 1:03d}",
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
            raise ValueError(
                f"could not construct 10 new runtime-distinct candidates for {family}: {selected}"
            )
    validate_candidates(rows)
    if len({row["candidate_id"] for row in rows}) != 100:
        raise ValueError("V2 candidate IDs must be unique")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/architecture-search/v2-candidates-100.json"),
    )
    args = parser.parse_args()
    candidates = generate_candidates_v2(args.seed)
    manifest = {
        "schema_version": "architecture-search-v2-manifest-v3",
        "catalog_version": CATALOG_VERSION,
        "candidate_count": len(candidates),
        "candidate_ids": [row["candidate_id"] for row in candidates],
        "family_allocation": {
            family: sum(row["family"] == family for row in candidates)
            for family, _, _ in FAMILIES
        },
        "seed_plan": [17, 29, 43],
        "training_steps": 1000,
        "parameter_target": 129600,
        "selection_policy": "multi_objective_pareto",
        "execution_status": "blueprints_only_not_compiled_or_trained",
        "runtime_identity_policy": "unique runtime factor signature excluding width-prior-only variation",
        "factor_uniqueness": {
            "unique_runtime_signatures": len({_runtime_signature(row["family"], row["factors"]) for row in candidates}),
            "overlap_with_v1": 0,
        },
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "candidate_count": len(candidates),
        "catalog": CATALOG_VERSION,
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
