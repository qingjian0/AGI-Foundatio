"""Compile 100 architecture blueprints into explicit, countable G0 graphs.

The emitted graphs are parameterized specifications, not instantiated PyTorch
models. Counts cover trainable tensors declared by this compiler; external
memory slots and retrieval indexes are reported separately as runtime state.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.generate_architecture_candidates import generate_candidates, validate_candidates
except ModuleNotFoundError:  # Direct script execution places scripts/ on sys.path.
    from generate_architecture_candidates import generate_candidates, validate_candidates

SCHEMA_VERSION = "g0-graph-v1"
VOCAB_SIZE = 256
WIDTHS = {"narrow": 32, "medium": 48, "wide": 64}
DEPTHS = {"shallow": 1, "medium": 2, "deep": 3}
CONTEXTS = {"short": 128, "long": 256}


def _linear(inp: int, out: int, bias: bool = True) -> int:
    return inp * out + (out if bias else 0)


def _base(width: int) -> int:
    # Untied byte embedding and output projection, plus final RMSNorm.
    return 2 * VOCAB_SIZE * width + 2 * width


def _transformer(width: int, depth: int, ffn: int, position: str, context: int) -> int:
    block = 4 * width * width + 4 * width
    block += 2 * width * ffn + ffn + width
    block += 4 * width  # two affine normalization layers
    if position == "relative":
        block += 4 * (2 * context - 1)  # four-head relative bias table
    return depth * block


def _recurrent(width: int, depth: int, cell: str) -> int:
    gates = {"simple_rnn": 1, "gru": 3, "lstm": 4}[cell]
    return depth * (2 * gates * width * width + 2 * gates * width)


def _ssm(width: int, depth: int, state_dim: int, kernel: int) -> int:
    per_layer = 3 * width * width + 3 * width
    per_layer += width * kernel + 3 * width * state_dim
    return depth * per_layer


def _memory_controller(width: int, depth: int, hierarchical: bool = False) -> int:
    controller = depth * (6 * width * width + 6 * width)
    if hierarchical:
        controller += 4 * width * width + 4 * width
    else:
        controller += 3 * width * width + 3 * width
    return controller


def compile_candidate(candidate: dict[str, Any], width_override: int | None = None) -> dict[str, Any]:
    """Return a concrete graph specification and exact formula count."""
    family = candidate["family"]
    factors = candidate["factors"]
    profile_width = WIDTHS[factors["width_profile"]]
    width = profile_width if width_override is None else width_override
    depth = DEPTHS[factors["depth_profile"]]
    context = CONTEXTS[factors["context_profile"]]
    ffn = 4 * width
    graph: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "input": {"type": "byte_ids", "vocab_size": VOCAB_SIZE, "embedding_dim": width},
        "output": {"type": "autoregressive_byte_logits", "vocab_size": VOCAB_SIZE, "projection_dim": width},
        "width": width,
        "profile_width": profile_width,
        "depth": depth,
        "context_length": context,
        "normalization": "rms_norm",
        "activation": "silu",
        "residual_policy": "pre_norm_residual",
        "components": [],
        "runtime_state": {"external_memory_slots": 0, "retrieval_index": "none"},
    }
    params = _base(width)
    active_params = params
    if family == "transformer":
        graph["components"] = [{
            "type": "transformer_stack", "layers": depth, "hidden": width,
            "heads": 4, "head_dim": width // 4, "ffn": ffn,
            "attention": factors["attention"], "position": factors["position"],
            "norm": factors["norm"], "window": context if factors["attention"] == "local" else None,
            "causal": True, "weight_sharing": False,
        }]
        params += _transformer(width, depth, ffn, factors["position"], context)
    elif family == "recurrent":
        graph["components"] = [{
            "type": factors["cell"], "layers": depth, "input_dim": width,
            "hidden_dim": width, "state": factors["state"], "state_dim": width,
            "state_handoff": "layerwise_hidden",
            "parallel_scales": 2 if factors["state"] == "multi_scale" else 1,
        }]
        params += _recurrent(width, depth, factors["cell"]) * (
            2 if factors["state"] == "multi_scale" else 1
        )
    elif family == "episodic_memory":
        slots = 32 if factors["width_profile"] == "narrow" else 64
        graph["components"] = [
            {"type": "gru_controller", "layers": depth, "hidden": width},
            {"type": "episodic_read_write", "key_dim": width, "value_dim": width,
             "read": factors["read"], "write": factors["write"],
             "memory": factors["memory"], "top_k": 4},
        ]
        graph["runtime_state"]["external_memory_slots"] = slots
        params += _memory_controller(width, depth)
    elif family == "hierarchical_memory":
        working = 8
        episodic = 32 if factors["width_profile"] == "narrow" else 64
        long_term = 128 if factors["tiers"] == "working_episodic_long" else 0
        graph["components"] = [
            {"type": "gru_controller", "layers": depth, "hidden": width},
            {"type": "hierarchical_memory", "tiers": factors["tiers"],
             "working_slots": working, "episodic_slots": episodic,
             "long_term_slots": long_term, "consolidation": factors["consolidation"]},
        ]
        graph["runtime_state"]["external_memory_slots"] = working + episodic + long_term
        params += _memory_controller(width, depth, hierarchical=True)
    elif family == "retrieval_augmented":
        learned = factors["retriever"] in {"learned", "hybrid"}
        fusion_per_layer = (
            4 * width * width + 4 * width
            if factors["fusion"] == "cross_attention"
            else 2 * width * width + 2 * width
        )
        retriever = _linear(width, width) if learned else 0
        graph["components"] = [
            {"type": "retriever", "kind": factors["retriever"], "embedding_dim": width,
             "top_k": 4, "index": factors["index"]},
            {"type": "fusion", "kind": factors["fusion"], "layers": depth, "dim": width},
        ]
        graph["runtime_state"]["retrieval_index"] = factors["index"]
        graph["runtime_state"]["retrieval_top_k"] = 4
        params += retriever + depth * fusion_per_layer
    elif family == "state_space":
        state_dim = max(8, width // 4)
        kernel = 4
        graph["components"] = [{
            "type": factors["ssm"], "layers": depth, "hidden": width,
            "state_dim": state_dim, "conv_kernel": kernel,
            "scan": factors["scan"], "selective_dt": factors["ssm"] == "selective",
        }]
        params += _ssm(width, depth, state_dim, kernel)
    elif family == "iterative_reasoning":
        steps = {"shallow": 2, "medium": 4, "deep": 6}[factors["depth_profile"]]
        update = 6 * width * width + 6 * width if factors["refinement"] == "latent_recurrent" else 8 * width * width + 5 * width
        halting = width + 1 if factors["halting"] == "adaptive" else 0
        graph["components"] = [{
            "type": factors["refinement"], "latent_dim": width, "steps": steps,
            "shared_update_weights": True, "halting": factors["halting"],
        }]
        params += update + halting
    elif family == "dynamic_compute":
        gate = _linear(width, width)
        block = _transformer(width, 1, ffn, "rope", context)
        graph["components"] = [
            {"type": "transformer_compute_block", "hidden": width, "ffn": ffn, "heads": 4},
            {"type": "compute_gate", "kind": factors["gate"], "policy": factors["policy"],
             "gate_hidden": width, "min_depth": 1, "max_depth": depth},
        ]
        params += depth * block + gate
    elif family == "mixture_of_experts":
        experts = int(factors["experts"])
        router = _linear(width, experts)
        expert = 2 * width * ffn + ffn + width
        graph["components"] = [
            {"type": "shared_attention", "hidden": width, "heads": 4, "layers": depth},
            {"type": "sparse_experts", "count": experts, "top_k": 1 if factors["router"] == "top_1" else 2,
             "expert_hidden": ffn, "router": factors["router"], "balance": factors["balance"],
             "layers": depth},
        ]
        per_layer = 4 * width * width + 4 * width + experts * expert + router
        active_per_layer = (
            4 * width * width + 4 * width
            + (1 if factors["router"] == "top_1" else 2) * expert + router
        )
        params += depth * per_layer
        active_params += depth * active_per_layer
    elif family == "hybrid":
        combination = factors["combination"]
        graph["components"] = [{"type": "hybrid", "combination": combination,
                                "interface": factors["interface"], "interface_dim": width,
                                "component_order": combination.split("_plus_")}]
        interface = 2 * width * width + 2 * width
        if combination == "ssm_plus_retrieval":
            params += _ssm(width, depth, max(8, width // 4), 4) + _linear(width, width) + 4 * width * width + 4 * width + interface
        elif combination in {"transformer_plus_episodic", "transformer_plus_gated_memory"}:
            params += _transformer(width, depth, ffn, "rope", context) + _memory_controller(width, depth) + interface
            graph["runtime_state"]["external_memory_slots"] = 32 if width == 32 else 64
        elif combination == "transformer_plus_gru":
            params += _transformer(width, depth, ffn, "rope", context) + _recurrent(width, 1, "gru") + interface
        elif combination == "transformer_plus_iterative_reasoner":
            params += _transformer(width, depth, ffn, "rope", context) + 6 * width * width + 6 * width + interface
        elif combination == "gru_plus_hierarchical_memory":
            params += _recurrent(width, depth, "gru") + _memory_controller(width, depth, hierarchical=True) + interface
            graph["runtime_state"]["external_memory_slots"] = 168 if "long" in factors.get("tiers", "long") else 40
        else:
            raise ValueError(f"unsupported hybrid combination: {combination}")
    else:
        raise ValueError(f"unsupported family: {family}")
    graph["parameter_formula"] = {
        "version": SCHEMA_VERSION,
        "shared_io": "2*vocab_size*width + 2*width",
        "family": family,
        "formula_result": params,
    }
    graph["parameter_count"] = params
    graph["active_parameter_count_per_token"] = active_params if family == "mixture_of_experts" else params
    graph["parameter_target"] = candidate["parameter_target"]
    graph["parameter_delta"] = params - candidate["parameter_target"]
    graph["parameter_ratio"] = round(params / candidate["parameter_target"], 6)
    graph["budget_status"] = "within_20_percent" if abs(params - candidate["parameter_target"]) <= candidate["parameter_target"] * 0.2 else "outside_20_percent"
    return {**candidate, "compiled_graph": graph, "parameter_status": "formula_counted_not_instantiated"}


def compile_portfolio(candidates: list[dict[str, Any]], match_budget: bool = True) -> list[dict[str, Any]]:
    """Compile all candidates, optionally calibrating width to a common budget.

    Width is searched in multiples of four so four-head attention remains valid.
    The original width profile remains a prior/tie-breaker; family topology,
    depth, memory policy and context remain distinct across candidates.
    """
    validate_candidates(candidates)
    compiled: list[dict[str, Any]] = []
    for item in candidates:
        if not match_budget:
            compiled.append(compile_candidate(item))
            continue
        profile_width = WIDTHS[item["factors"]["width_profile"]]
        options = [compile_candidate(item, width_override=width) for width in range(16, 513, 4)]
        best = min(
            options,
            key=lambda row: (
                abs(row["compiled_graph"]["parameter_delta"]),
                abs(row["compiled_graph"]["width"] - profile_width),
                row["compiled_graph"]["width"],
            ),
        )
        graph = best["compiled_graph"]
        graph["budget_calibration"] = {
            "method": "nearest_formula_count_over_width_grid",
            "profile_width": profile_width,
            "selected_width": graph["width"],
            "search_min_width": 16,
            "search_max_width": 512,
            "search_step": 4,
            "absolute_error_ratio": round(abs(graph["parameter_delta"]) / graph["parameter_target"], 6),
        }
        compiled.append(best)
    return compiled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/architecture_search/compiled-candidates.g0.json"))
    args = parser.parse_args()
    compiled = compile_portfolio(generate_candidates())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(compiled, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = [item["compiled_graph"]["parameter_count"] for item in compiled]
    within = sum(item["compiled_graph"]["budget_status"] == "within_20_percent" for item in compiled)
    print(json.dumps({
        "candidate_count": len(compiled),
        "formula_counted": len(counts),
        "within_20_percent": within,
        "within_5_percent": sum(abs(item["compiled_graph"]["parameter_delta"]) <= item["compiled_graph"]["parameter_target"] * 0.05 for item in compiled),
        "within_10_percent": sum(abs(item["compiled_graph"]["parameter_delta"]) <= item["compiled_graph"]["parameter_target"] * 0.10 for item in compiled),
        "min_width": min(item["compiled_graph"]["width"] for item in compiled),
        "max_width": max(item["compiled_graph"]["width"] for item in compiled),
        "min_parameters": min(counts),
        "max_parameters": max(counts),
        "mean_parameters": round(sum(counts) / len(counts)),
        "not_instantiated": len(compiled),
    }, indent=2))


if __name__ == "__main__":
    main()
