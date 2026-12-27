"""Generate a deterministic, constrained portfolio of 100 architecture blueprints.

Blueprints are search specifications, not instantiated or trained neural networks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agi_ai.architecture_search import build_candidate_manifest

CATALOG_VERSION = "arch-search-v1"
FAMILIES: tuple[tuple[str, int, str], ...] = (
    ("transformer", 15, "Attention-based sequence modeling variants."),
    ("recurrent", 12, "Persistent recurrent hidden state."),
    ("episodic_memory", 12, "External episodic storage and content-addressed reads."),
    ("hierarchical_memory", 10, "Working, episodic, and consolidated memory tiers."),
    ("retrieval_augmented", 10, "External index retrieval followed by generation."),
    ("state_space", 10, "Structured state-space sequence processing."),
    ("iterative_reasoning", 10, "Repeated latent refinement under a compute budget."),
    ("dynamic_compute", 8, "Gated updates and adaptive computation."),
    ("mixture_of_experts", 7, "Sparse conditional expert activation."),
    ("hybrid", 6, "Cross-family combinations with explicit interfaces."),
)

_VARIANTS: dict[str, tuple[dict[str, Any], ...]] = {
    "transformer": (
        {"attention": "full", "position": "rope", "norm": "rms"},
        {"attention": "local", "position": "rope", "norm": "rms"},
        {"attention": "linear", "position": "relative", "norm": "rms"},
        {"attention": "chunked", "position": "rope", "norm": "layer"},
        {"attention": "full", "position": "alibi", "norm": "layer"},
    ),
    "recurrent": (
        {"cell": "simple_rnn", "state": "single"},
        {"cell": "gru", "state": "single"},
        {"cell": "lstm", "state": "single"},
        {"cell": "gru", "state": "multi_scale"},
    ),
    "episodic_memory": (
        {"memory": "fifo", "read": "content", "write": "append"},
        {"memory": "ring", "read": "content", "write": "gated"},
        {"memory": "key_value", "read": "cosine", "write": "gated"},
        {"memory": "key_value", "read": "top_k", "write": "append"},
    ),
    "hierarchical_memory": (
        {"tiers": "working_episodic", "consolidation": "none"},
        {"tiers": "working_episodic_long", "consolidation": "periodic"},
        {"tiers": "working_episodic_long", "consolidation": "gated"},
    ),
    "retrieval_augmented": (
        {"index": "dense", "retriever": "learned", "fusion": "cross_attention"},
        {"index": "sparse", "retriever": "bm25", "fusion": "gated"},
        {"index": "hybrid", "retriever": "hybrid", "fusion": "cross_attention"},
    ),
    "state_space": (
        {"ssm": "selective", "scan": "sequential"},
        {"ssm": "diagonal", "scan": "parallel"},
        {"ssm": "gated", "scan": "chunked"},
    ),
    "iterative_reasoning": (
        {"refinement": "latent_recurrent", "halting": "fixed"},
        {"refinement": "latent_recurrent", "halting": "adaptive"},
        {"refinement": "scratchpad", "halting": "fixed"},
    ),
    "dynamic_compute": (
        {"gate": "update", "policy": "adaptive_depth"},
        {"gate": "retain_write", "policy": "fixed_depth"},
        {"gate": "early_exit", "policy": "adaptive_depth"},
        {"gate": "token_router", "policy": "conditional"},
    ),
    "mixture_of_experts": (
        {"router": "top_1", "experts": 4, "balance": "aux_loss"},
        {"router": "top_2", "experts": 4, "balance": "aux_loss"},
        {"router": "top_2", "experts": 8, "balance": "expert_choice"},
    ),
    "hybrid": (
        {"combination": "transformer_plus_episodic", "interface": "cross_attention"},
        {"combination": "transformer_plus_gru", "interface": "segment_state"},
        {"combination": "ssm_plus_retrieval", "interface": "retrieval_fusion"},
        {"combination": "transformer_plus_gated_memory", "interface": "gated_read_write"},
        {"combination": "transformer_plus_iterative_reasoner", "interface": "latent_loop"},
        {"combination": "gru_plus_hierarchical_memory", "interface": "multi_tier_read"},
    ),
}

_BACKBONE = {
    "transformer": "transformer",
    "recurrent": "gru_or_rnn",
    "episodic_memory": "recurrent",
    "hierarchical_memory": "transformer",
    "retrieval_augmented": "transformer",
    "state_space": "state_space",
    "iterative_reasoning": "transformer",
    "dynamic_compute": "transformer",
    "mixture_of_experts": "transformer",
    "hybrid": "hybrid",
}


def _variant_for(family: str, index: int, seed: int) -> dict[str, Any]:
    variants = _VARIANTS[family]
    rotated_index = (index + seed) % len(variants)
    factors = dict(variants[rotated_index])
    factors["width_profile"] = ("narrow", "medium", "wide")[(index + seed) % 3]
    factors["depth_profile"] = ("shallow", "medium", "deep")[
        ((index + seed) // 3) % 3
    ]
    factors["context_profile"] = ("short", "long")[
        ((index + seed) // 9) % 2
    ]
    return factors


def generate_candidates(seed: int = 20261210, count: int = 100) -> list[dict[str, Any]]:
    """Generate a stable stratified portfolio with explicit variant diversity."""
    if count != sum(n for _, n, _ in FAMILIES):
        raise ValueError(f"catalog v1 requires exactly 100 candidates, got {count}")
    candidates: list[dict[str, Any]] = []
    for family, family_count, hypothesis in FAMILIES:
        for ordinal in range(family_count):
            factors = _variant_for(family, ordinal, seed)
            candidate_id = f"{family[:3].upper()}-{ordinal + 1:03d}"
            candidates.append(
                {
                    "candidate_id": candidate_id,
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
                }
            )
    validate_candidates(candidates)
    return candidates


def validate_candidates(candidates: list[dict[str, Any]]) -> None:
    """Reject count, identity, family-allocation, and compatibility errors."""
    versions = {item.get("catalog_version") for item in candidates}
    if len(versions) != 1:
        raise ValueError("candidate portfolio must contain exactly one catalog version")
    version = next(iter(versions))
    if version == "arch-search-v2":
        expected = {family: 10 for family, _, _ in FAMILIES}
    elif version == CATALOG_VERSION:
        expected = {family: n for family, n, _ in FAMILIES}
    else:
        raise ValueError(f"unsupported catalog version: {version}")
    if len(candidates) != 100:
        raise ValueError("candidate portfolio must contain exactly 100 entries")
    ids = [item["candidate_id"] for item in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("candidate IDs must be unique")
    configs = [
        (item["family"], json.dumps(item["factors"], sort_keys=True))
        for item in candidates
    ]
    if len(configs) != len(set(configs)):
        raise ValueError("architecture factor configurations must be unique")
    actual: dict[str, int] = {}
    for item in candidates:
        family = item["family"]
        if family not in expected:
            raise ValueError(f"unknown family: {family}")
        actual[family] = actual.get(family, 0) + 1
        if item["lifecycle_status"] != "blueprint_only":
            raise ValueError("generator must not claim candidates are implemented")
        factors = item["factors"]
        if family == "retrieval_augmented" and not factors.get("retriever"):
            raise ValueError("retrieval architecture requires a retriever")
        if family == "mixture_of_experts" and not factors.get("router"):
            raise ValueError("MoE architecture requires a router")
        if family == "hybrid" and not factors.get("interface"):
            raise ValueError("hybrid architecture requires an explicit interface")
    if actual != expected:
        raise ValueError(f"family allocation mismatch: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Generate the 100-blueprint JSON portfolio")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--target-parameters", type=int, default=10_000_000)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--candidates-per-family", type=int, default=100)
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("configs/architecture_search/candidates-10m-v1.jsonl"),
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path("configs/architecture_search/summary-10m-v1.json"),
    )
    args = parser.parse_args()

    if args.output is not None:
        candidates = generate_candidates(seed=args.seed, count=args.count)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(candidates, indent=2) + "\n", encoding="utf-8")
        return

    manifest = build_candidate_manifest(
        target_parameters=args.target_parameters,
        tolerance=args.tolerance,
        candidates_per_family=args.candidates_per_family,
    )
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for candidate in manifest["candidates"]:
            handle.write(json.dumps(candidate, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {key: value for key, value in manifest.items() if key != "candidates"}
    args.output_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"generated={manifest['candidate_count']} "
        f"families={manifest['family_count']} "
        f"unique_configs={manifest['unique_configuration_count']} "
        f"output={args.output_jsonl}"
    )


if __name__ == "__main__":
    main()
