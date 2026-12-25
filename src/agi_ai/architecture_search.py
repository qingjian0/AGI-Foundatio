"""Deterministic static search space and audit helpers for AGI-100M architectures.

Candidate parameter counts are analytical estimates for declared templates. They
must not be confused with counts from instantiated, executable model modules.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any

TARGET_PARAMETERS = 10_000_000
DEFAULT_TOLERANCE = 0.02
VOCAB_SIZE = 16_384
MAX_SEQUENCE_LENGTH = 2_048
FAMILY_NAMES = (
    "transformer_mha",
    "transformer_gqa_mqa",
    "local_sliding_attention",
    "linear_kernel_attention",
    "state_space",
    "rwkv_like",
    "retention_retnet",
    "gated_rnn_gru",
    "hybrid_attention_recurrence",
    "memory_augmented",
)
FFN_MULTIPLIERS = tuple(index / 4 for index in range(5, 19))
HIDDEN_SIZES = tuple(range(160, 545, 16))
LAYER_COUNTS = tuple(range(1, 21))
HEAD_COUNTS = (2, 4, 8, 16, 32)


def _digest_int(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16)


def _ssm_layer_parameters(hidden: int, inner: int, state: int, conv: int, dt_rank: int) -> int:
    # Mamba-like template: in/out projections, depthwise convolution, x/dt
    # projections, state transition parameters, and one pre-normalization.
    return (
        2 * hidden * inner
        + inner * conv
        + inner * (dt_rank + 2 * state)
        + dt_rank * inner
        + inner * state
        + inner
        + inner * hidden
        + hidden
    )


def _extras_for(family: str, hidden: int, layers: int, ratio: float, heads: int) -> dict[str, Any]:
    seed = _digest_int(f"{family}:{hidden}:{layers}:{ratio:.2f}:{heads}")
    config: dict[str, Any] = {}
    if family == "transformer_gqa_mqa":
        kv_heads = sorted({max(1, heads // 8), max(1, heads // 4), max(1, heads // 2), heads})
        config["kv_heads"] = kv_heads[seed % len(kv_heads)]
    elif family == "local_sliding_attention":
        windows = (128, 256, 512, 1024)
        config["window_size"] = windows[seed % len(windows)]
        config["global_attention_every"] = (0, 4, 8)[(seed // 7) % 3]
    elif family == "linear_kernel_attention":
        features = (max(16, hidden // 4), max(16, hidden // 2), hidden)
        config["feature_dim"] = features[seed % len(features)]
        config["kernel"] = ("elu_plus_one", "positive_softmax", "relu_squared")[
            (seed // 11) % 3
        ]
    elif family in {"state_space", "hybrid_attention_recurrence"}:
        states = (max(8, hidden // 32), max(8, hidden // 16), max(8, hidden // 8))
        config["state_size"] = states[seed % len(states)]
        config["conv_kernel"] = (3, 4, 7)[(seed // 5) % 3]
        config["dt_rank"] = max(8, hidden // 16)
        config["inner_size"] = round(hidden * ratio)
        if family == "hybrid_attention_recurrence":
            config["attention_fraction"] = (0.25, 0.5, 0.75)[(seed // 13) % 3]
            config["layer_layout"] = ("alternating", "attention_first", "state_first")[
                (seed // 17) % 3
            ]
    elif family == "rwkv_like":
        config["channel_size"] = round(hidden * ratio)
        config["time_mix_rank"] = max(8, hidden // 16)
        config["time_mix_variant"] = ("low_rank", "full_rank")[(seed // 3) % 2]
    elif family == "retention_retnet":
        config["retention_heads"] = heads
        config["chunk_size"] = (64, 128, 256)[seed % 3]
        config["decay_schedule"] = ("geometric", "learned_per_head")[(seed // 5) % 2]
    elif family == "gated_rnn_gru":
        config["recurrent_size"] = round(hidden * ratio)
        config["cell_type"] = ("gru", "lstm")[(seed // 7) % 2]
    elif family == "memory_augmented":
        config["memory_slots"] = (16, 32, 64, 128)[seed % 4]
        config["memory_heads"] = heads
        config["read_write_policy"] = ("parallel_read", "gated_read", "write_then_read")[
            (seed // 5) % 3
        ]
    return config


def estimate_trainable_parameters(config: dict[str, Any]) -> int:
    """Analytical trainable-scalar count for the declared parameter-free templates."""
    family = str(config["family"])
    hidden = int(config["hidden_size"])
    layers = int(config["n_layers"])
    vocab = int(config.get("vocab_size", VOCAB_SIZE))
    heads = int(config.get("n_heads", 1))
    ffn = int(config.get("ffn_hidden_size", round(hidden * 4)))
    if min(hidden, layers, vocab, heads, ffn) <= 0 or hidden % heads:
        raise ValueError("invalid hidden, layer, vocabulary, head, or FFN dimensions")

    embeddings_and_final_norm = vocab * hidden + hidden
    ffn_parameters = 3 * hidden * ffn
    mha_attention = 4 * hidden * hidden
    standard_block = mha_attention + ffn_parameters + 2 * hidden

    if family in {"transformer_mha", "local_sliding_attention"}:
        per_layer = standard_block
    elif family == "transformer_gqa_mqa":
        kv_heads = int(config["kv_heads"])
        if kv_heads <= 0 or heads % kv_heads:
            raise ValueError("kv_heads must be a positive divisor of n_heads")
        kv_width = hidden * kv_heads // heads
        per_layer = 2 * hidden * hidden + 2 * hidden * kv_width + ffn_parameters + 2 * hidden
    elif family == "linear_kernel_attention":
        feature_dim = int(config["feature_dim"])
        per_layer = (
            2 * hidden * heads * feature_dim
            + 2 * hidden * hidden
            + ffn_parameters
            + 2 * hidden
        )
    elif family == "state_space":
        inner = int(config.get("channel_size", config["inner_size"]))
        state = int(config["state_size"])
        per_layer = (
            2 * hidden * inner
            + 2 * inner * state
            + state
            + inner * hidden
            + ffn_parameters
            + 2 * hidden
        )
    elif family == "rwkv_like":
        channel = int(config.get("channel_size", ffn))
        per_layer = (
            3 * hidden * hidden
            + hidden * channel
            + ffn_parameters
            + 3 * hidden
        )
    elif family == "retention_retnet":
        per_layer = 4 * hidden * hidden + ffn_parameters + 2 * hidden + heads
    elif family == "gated_rnn_gru":
        recurrent = int(config["recurrent_size"])
        gates = 3 if config["cell_type"] == "gru" else 4
        per_layer = (
            gates * recurrent * hidden
            + gates * recurrent * recurrent
            + 2 * gates * recurrent
            + recurrent * hidden
            + ffn_parameters
            + 2 * hidden
        )
    elif family == "hybrid_attention_recurrence":
        attention_layers = max(
            1, min(layers - 1, round(layers * float(config["attention_fraction"])))
        ) if layers > 1 else 1
        state_layers = layers - attention_layers
        inner = int(config.get("channel_size", config["inner_size"]))
        state = int(config["state_size"])
        state_params = (
            2 * hidden * inner
            + 2 * inner * state
            + state
            + inner * hidden
            + ffn_parameters
            + 2 * hidden
        )
        per_layer_total = attention_layers * standard_block + state_layers * state_params
        return embeddings_and_final_norm + per_layer_total
    elif family == "memory_augmented":
        slots = int(config["memory_slots"])
        # Each layer owns its memory slots, four bias-free read projections,
        # one SwiGLU FFN, and the two RMSNorm scales.
        per_layer = 4 * hidden * hidden + ffn_parameters + 2 * hidden + slots * hidden
        return embeddings_and_final_norm + layers * per_layer
    else:
        raise ValueError(f"unknown architecture family: {family}")

    return embeddings_and_final_norm + layers * per_layer


def _cache_bytes(config: dict[str, Any]) -> int:
    family = str(config["family"])
    hidden = int(config["hidden_size"])
    layers = int(config["n_layers"])
    context = int(config.get("max_seq_len", MAX_SEQUENCE_LENGTH))
    heads = int(config.get("n_heads", 1))
    dtype_bytes = 2  # Estimated FP16/BF16 inference cache.
    if family == "transformer_gqa_mqa":
        kv_width = hidden * int(config["kv_heads"]) // heads
        return 2 * layers * kv_width * context * dtype_bytes
    if family == "local_sliding_attention":
        return 2 * layers * hidden * min(context, int(config["window_size"])) * dtype_bytes
    if family in {"transformer_mha", "retention_retnet", "memory_augmented"}:
        base = 2 * layers * hidden * context * dtype_bytes
        if family == "memory_augmented":
            base += int(config["memory_slots"]) * hidden * dtype_bytes
        return base
    if family == "linear_kernel_attention":
        return layers * heads * int(config["feature_dim"]) * dtype_bytes
    if family == "state_space":
        return layers * int(config["inner_size"]) * (
            int(config["state_size"]) + int(config["conv_kernel"])
        ) * dtype_bytes
    if family == "rwkv_like":
        return layers * (5 * hidden + int(config["time_mix_rank"])) * dtype_bytes
    if family == "gated_rnn_gru":
        return layers * int(config["recurrent_size"]) * dtype_bytes
    if family == "hybrid_attention_recurrence":
        attention_layers = (
            max(1, min(layers - 1, round(layers * float(config["attention_fraction"]))))
            if layers > 1
            else 1
        )
        state_layers = layers - attention_layers
        return (
            2 * attention_layers * hidden * context * dtype_bytes
            + state_layers * int(config["inner_size"])
            * (int(config["state_size"]) + int(config["conv_kernel"])) * dtype_bytes
        )
    raise ValueError(f"unknown architecture family: {family}")


def _candidate_pool(family: str, target_parameters: int, tolerance: float) -> list[dict[str, Any]]:
    lower = int(target_parameters * (1 - tolerance))
    upper = int(target_parameters * (1 + tolerance))
    pool: list[dict[str, Any]] = []
    for hidden, layers, ratio, heads in itertools.product(
        HIDDEN_SIZES, LAYER_COUNTS, FFN_MULTIPLIERS, HEAD_COUNTS
    ):
        if hidden % heads:
            continue
        if family == "hybrid_attention_recurrence" and layers < 2:
            continue
        config: dict[str, Any] = {
            "family": family,
            "vocab_size": VOCAB_SIZE,
            "max_seq_len": MAX_SEQUENCE_LENGTH,
            "hidden_size": hidden,
            "n_layers": layers,
            "n_heads": heads,
            "ffn_multiplier": ratio,
            "ffn_hidden_size": round(hidden * ratio),
            "norm": "RMSNorm",
            "embedding": "tied_input_output",
            "linear_bias": False,
        }
        config.update(_extras_for(family, hidden, layers, ratio, heads))
        parameter_count = estimate_trainable_parameters(config)
        if lower <= parameter_count <= upper:
            config_json = json.dumps(config, sort_keys=True, separators=(",", ":"))
            fingerprint = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
            pool.append(
                {
                    "config": config,
                    "estimated_trainable_parameters": parameter_count,
                    "parameter_delta_pct": (parameter_count - target_parameters)
                    / target_parameters
                    * 100,
                    "config_fingerprint": fingerprint,
                }
            )
    return pool


def build_candidate_manifest(
    target_parameters: int = TARGET_PARAMETERS,
    tolerance: float = DEFAULT_TOLERANCE,
    candidates_per_family: int = 100,
) -> dict[str, Any]:
    """Build a deterministic, target-matched static candidate set."""
    if target_parameters <= 0 or not 0 < tolerance < 1 or candidates_per_family <= 0:
        raise ValueError("target, tolerance, and candidates_per_family must be positive")
    candidates: list[dict[str, Any]] = []
    family_summaries: list[dict[str, Any]] = []
    for family in FAMILY_NAMES:
        pool = _candidate_pool(family, target_parameters, tolerance)
        if len(pool) < candidates_per_family:
            raise RuntimeError(
                f"{family} has only {len(pool)} candidates in the parameter window; "
                f"{candidates_per_family} required"
            )
        pool.sort(
            key=lambda row: (
                abs(row["estimated_trainable_parameters"] - target_parameters),
                row["config_fingerprint"],
            )
        )
        selected = pool[:candidates_per_family]
        family_candidates = []
        for index, row in enumerate(selected, start=1):
            config = row["config"]
            layer_weight_count = max(
                0,
                row["estimated_trainable_parameters"]
                - int(config["vocab_size"]) * int(config["hidden_size"])
                - int(config["hidden_size"]),
            )
            seq_len = int(config["max_seq_len"])
            approx_flops = (
                2 * layer_weight_count
                + 4 * seq_len * int(config["hidden_size"]) * int(config["n_layers"])
            )
            candidate = {
                "candidate_id": f"{family}-{index:03d}",
                "family": family,
                "config": config,
                "estimated_trainable_parameters": row["estimated_trainable_parameters"],
                "parameter_delta_pct": round(row["parameter_delta_pct"], 6),
                "estimated_forward_flops_per_token": approx_flops,
                "estimated_cache_bytes_at_context": _cache_bytes(config),
                "cache_dtype_assumption": "fp16_or_bf16",
                "config_fingerprint": row["config_fingerprint"],
                "parameter_count_kind": "analytical_template_estimate_not_instantiated",
                "status": "static_candidate_not_trained",
            }
            candidates.append(candidate)
            family_candidates.append(candidate)
        family_summaries.append(
            {
                "family": family,
                "pool_size_in_parameter_window": len(pool),
                "selected": len(family_candidates),
                "unique_configurations": len(
                    {item["config_fingerprint"] for item in family_candidates}
                ),
                "min_estimated_parameters": min(
                    item["estimated_trainable_parameters"] for item in family_candidates
                ),
                "max_estimated_parameters": max(
                    item["estimated_trainable_parameters"] for item in family_candidates
                ),
            }
        )
    fingerprints = [row["config_fingerprint"] for row in candidates]
    return {
        "schema_version": "agi100m-architecture-candidates-1.0",
        "target_parameters": target_parameters,
        "tolerance_pct": tolerance * 100,
        "vocab_size": VOCAB_SIZE,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "candidate_count": len(candidates),
        "family_count": len(FAMILY_NAMES),
        "unique_configuration_count": len(set(fingerprints)),
        "candidate_status": "static_design_only",
        "structural_family_count": len(FAMILY_NAMES),
        "configuration_count_is_not_topology_count": True,
        "parameter_count_warning": (
            "Counts are analytical estimates for declared templates. They are not "
            "instantiated-model tensor counts and do not establish executable validity."
        ),
        "flops_warning": "FLOPs are rough forward-pass estimates, not profiler measurements.",
        "cache_warning": "Cache sizes are analytical estimates at the configured context length.",
        "family_summaries": family_summaries,
        "candidates": candidates,
    }


def audit_torch_model(model: Any, candidate_id: str = "unlabelled") -> dict[str, Any]:
    """Count unique parameter tensors in an instantiated PyTorch module."""
    rows: dict[int, dict[str, Any]] = {}
    aliases: list[dict[str, Any]] = []
    for name, parameter in model.named_parameters(recurse=True, remove_duplicate=False):
        key = id(parameter)
        if key in rows:
            rows[key]["aliases"].append(name)
            aliases.append({"alias": name, "canonical_name": rows[key]["name"]})
            continue
        rows[key] = {
            "name": name,
            "shape": list(parameter.shape),
            "numel": int(parameter.numel()),
            "trainable": bool(parameter.requires_grad),
            "aliases": [],
        }
    parameters = list(rows.values())
    trainable = [item for item in parameters if item["trainable"]]
    frozen = [item for item in parameters if not item["trainable"]]
    return {
        "candidate_id": candidate_id,
        "count_kind": "instantiated_unique_parameter_tensors",
        "total_unique_parameters": sum(item["numel"] for item in parameters),
        "trainable_parameters": sum(item["numel"] for item in trainable),
        "frozen_parameters": sum(item["numel"] for item in frozen),
        "unique_tensor_count": len(parameters),
        "trainable_tensor_count": len(trainable),
        "frozen_tensor_count": len(frozen),
        "tied_parameter_aliases": aliases,
        "parameters": parameters,
    }
