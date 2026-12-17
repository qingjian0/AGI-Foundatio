"""Family-native 10M causal ELU+1 linear-attention reference.

This is a standalone recurrent feature-accumulator implementation for
F10-LIN-019. It is not an exact RetNet, GLA, or DeltaNet reproduction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

VOCAB_SIZE = 256
DEFAULT_TARGET_PARAMETERS = 10_000_000
EPSILON = 1e-6


class UnsupportedLinearAttentionCandidateError(ValueError):
    """Raised when a candidate mechanism has no faithful implementation."""


@dataclass(frozen=True)
class LinearAttentionBudgetSolution:
    target_parameters: int
    tolerance_pct: float
    trainable_parameters_formula: int
    relative_error_pct: float
    hidden_width: int
    feature_dim: int
    feed_forward_width: int
    layer_count: int
    context_length: int
    kernel_map: str
    recurrent_update: str
    position: str
    tied_embeddings: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LinearAttentionLayerState:
    accumulator: Tensor
    normalizer: Tensor


@dataclass(frozen=True)
class LinearAttentionState:
    layers: tuple[LinearAttentionLayerState, ...]


def linear_attention_parameter_count(
    hidden_width: int,
    feature_dim: int,
    feed_forward_width: int,
    layer_count: int,
) -> int:
    """Count trainable scalars for the tied-byte-embedding reference."""
    if min(hidden_width, feature_dim, feed_forward_width, layer_count) <= 0:
        raise ValueError("all dimensions must be positive")
    d, m, f, depth = hidden_width, feature_dim, feed_forward_width, layer_count
    return VOCAB_SIZE * d + 2 * d + depth * (
        2 * d * m + 2 * m + 2 * d * d + 5 * d + 2 * d * f + f
    )


def solve_linear_attention_budget(
    candidate: dict[str, Any],
    *,
    max_hidden_width: int = 4096,
) -> LinearAttentionBudgetSolution:
    """Solve integer dimensions while preserving the candidate mechanisms."""
    if candidate.get("family") != "linear_attention":
        raise UnsupportedLinearAttentionCandidateError(
            "candidate family must be linear_attention"
        )
    factors = candidate.get("factors", {})
    expected = {
        "kernel_map": "elu_plus_one",
        "recurrent_update": "additive_accumulator",
        "position": "none",
    }
    unsupported = [
        f"{key}={factors.get(key)!r} is unsupported; this compiler requires {value!r}"
        for key, value in expected.items()
        if factors.get(key) != value
    ]
    if unsupported:
        raise UnsupportedLinearAttentionCandidateError("; ".join(unsupported))

    feature_dim = int(factors.get("feature_dim", 0))
    layer_count = int(factors.get("depth", 0))
    context_length = int(factors.get("context", 0))
    target = int(candidate.get("parameter_target", DEFAULT_TARGET_PARAMETERS))
    tolerance_pct = float(candidate.get("parameter_tolerance_pct", 1.0))
    if min(feature_dim, layer_count, context_length, target) <= 0:
        raise ValueError("feature_dim, depth, context, and target must be positive")
    if tolerance_pct < 0 or max_hidden_width < 1:
        raise ValueError("tolerance must be non-negative and max_hidden_width positive")

    best: tuple[tuple[int, int], int, int, int] | None = None
    for width in range(1, max_hidden_width + 1):
        ffn_width = 2 * width
        count = linear_attention_parameter_count(width, feature_dim, ffn_width, layer_count)
        error = abs(count - target)
        if error * 100 > target * tolerance_pct:
            continue
        score = (error, width)
        if best is None or score < best[0]:
            best = (score, width, ffn_width, count)
    if best is None:
        raise ValueError(
            f"no linear-attention dimensions fit {target:,} parameters "
            f"within {tolerance_pct:.3f}%"
        )

    _, width, ffn_width, count = best
    return LinearAttentionBudgetSolution(
        target_parameters=target,
        tolerance_pct=tolerance_pct,
        trainable_parameters_formula=count,
        relative_error_pct=100.0 * abs(count - target) / target,
        hidden_width=width,
        feature_dim=feature_dim,
        feed_forward_width=ffn_width,
        layer_count=layer_count,
        context_length=context_length,
        kernel_map=expected["kernel_map"],
        recurrent_update=expected["recurrent_update"],
        position=expected["position"],
        tied_embeddings=True,
    )


class _RMSScaleNorm(nn.Module):
    """RMS normalization with one learned scale vector."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + EPSILON)
        return x * scale.to(x.dtype) * self.weight


class _AffineRMSNorm(nn.Module):
    """Final RMS normalization with learned scale and bias."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + EPSILON)
        return x * scale.to(x.dtype) * self.weight + self.bias


class _LinearAttentionBlock(nn.Module):
    def __init__(self, solution: LinearAttentionBudgetSolution) -> None:
        super().__init__()
        width = solution.hidden_width
        features = solution.feature_dim
        ffn = solution.feed_forward_width
        self.width = width
        self.feature_dim = features

        self.attention_norm = _RMSScaleNorm(width)
        self.query = nn.Linear(width, features, bias=True)
        self.key = nn.Linear(width, features, bias=True)
        self.value = nn.Linear(width, width, bias=True)
        self.attention_output = nn.Linear(width, width, bias=True)

        self.feed_forward_norm = _RMSScaleNorm(width)
        self.feed_forward_up = nn.Linear(width, ffn, bias=True)
        self.feed_forward_down = nn.Linear(ffn, width, bias=True)

    def initial_state(
        self, batch_size: int, *, device: torch.device, dtype: torch.dtype
    ) -> LinearAttentionLayerState:
        return LinearAttentionLayerState(
            accumulator=torch.zeros(
                batch_size, self.feature_dim, self.width, device=device, dtype=dtype
            ),
            normalizer=torch.zeros(
                batch_size, self.feature_dim, device=device, dtype=dtype
            ),
        )

    def step(
        self, x: Tensor, state: LinearAttentionLayerState
    ) -> tuple[Tensor, LinearAttentionLayerState]:
        normalized = self.attention_norm(x)
        query = F.elu(self.query(normalized)) + 1.0
        key = F.elu(self.key(normalized)) + 1.0
        value = self.value(normalized)

        accumulator = state.accumulator + torch.einsum("bm,bd->bmd", key, value)
        normalizer = state.normalizer + key
        numerator = torch.einsum("bm,bmd->bd", query, accumulator)
        denominator = torch.einsum("bm,bm->b", query, normalizer)
        attended = numerator / denominator.unsqueeze(-1).clamp_min(EPSILON)
        x = x + self.attention_output(attended)

        feed_forward = self.feed_forward_norm(x)
        feed_forward = F.silu(self.feed_forward_up(feed_forward))
        x = x + self.feed_forward_down(feed_forward)
        return x, LinearAttentionLayerState(accumulator, normalizer)

    def scan_chunk(
        self,
        hidden: Tensor,
        accumulator: Tensor,
        normalizer: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Vectorize a causal chunk and return its outputs and recurrent boundary."""
        if hidden.shape[1] == 0:
            return hidden, accumulator, normalizer

        normalized = self.attention_norm(hidden)
        query = F.elu(self.query(normalized)) + 1.0
        key = F.elu(self.key(normalized)) + 1.0
        value = self.value(normalized)

        # [batch, time, feature, hidden] stores each token's k ⊗ v update.
        # Prefix sums reproduce the per-token recurrent state without a Python
        # loop over time; the outer model still checkpoints bounded chunks.
        key_value = key.unsqueeze(-1) * value.unsqueeze(-2)
        prefix_accumulator = torch.cumsum(key_value, dim=1)
        prefix_accumulator = prefix_accumulator + accumulator.unsqueeze(1)
        prefix_normalizer = torch.cumsum(key, dim=1) + normalizer.unsqueeze(1)

        numerator = torch.einsum("btm,btmd->btd", query, prefix_accumulator)
        denominator = (query * prefix_normalizer).sum(dim=-1)
        attended = numerator / denominator.unsqueeze(-1).clamp_min(EPSILON)
        hidden = hidden + self.attention_output(attended)

        feed_forward = self.feed_forward_norm(hidden)
        feed_forward = F.silu(self.feed_forward_up(feed_forward))
        hidden = hidden + self.feed_forward_down(feed_forward)

        next_accumulator = accumulator + key_value.sum(dim=1)
        next_normalizer = normalizer + key.sum(dim=1)
        return hidden, next_accumulator, next_normalizer


class LinearAttentionFamilyModel(nn.Module):
    """10M ELU+1 causal linear-attention model with explicit recurrent state."""

    def __init__(
        self,
        candidate: dict[str, Any],
        *,
        max_hidden_width: int = 4096,
        activation_checkpoint_chunk_size: int | None = 64,
    ) -> None:
        super().__init__()
        if activation_checkpoint_chunk_size is not None and activation_checkpoint_chunk_size < 1:
            raise ValueError("activation_checkpoint_chunk_size must be positive or None")
        self.activation_checkpoint_chunk_size = activation_checkpoint_chunk_size
        self.solution = solve_linear_attention_budget(candidate, max_hidden_width=max_hidden_width)
        width = self.solution.hidden_width
        self.embedding = nn.Embedding(VOCAB_SIZE, width)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [_LinearAttentionBlock(self.solution) for _ in range(self.solution.layer_count)]
        )
        self.output_norm = _AffineRMSNorm(width)
        actual = self.count_parameters()
        expected = self.solution.trainable_parameters_formula
        if actual != expected:
            raise RuntimeError(
                f"linear-attention formula has {expected:,} parameters, "
                f"but the model instantiated {actual:,}"
            )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def initial_state(self, batch_size: int) -> LinearAttentionState:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        parameter = self.embedding.weight
        return LinearAttentionState(
            tuple(
                block.initial_state(batch_size, device=parameter.device, dtype=parameter.dtype)
                for block in self.blocks
            )
        )

    def _validate_state(self, state: LinearAttentionState, batch_size: int) -> None:
        if not isinstance(state, LinearAttentionState):
            raise TypeError("state must be a LinearAttentionState")
        if len(state.layers) != len(self.blocks):
            raise ValueError("state layer count does not match model depth")
        for layer_state in state.layers:
            if layer_state.accumulator.shape != (
                batch_size, self.solution.feature_dim, self.solution.hidden_width
            ):
                raise ValueError("state accumulator has an incompatible shape")
            if layer_state.normalizer.shape != (batch_size, self.solution.feature_dim):
                raise ValueError("state normalizer has an incompatible shape")

    def parameter_manifest(self) -> dict[str, Any]:
        state_elements = self.solution.layer_count * (
            self.solution.feature_dim * self.solution.hidden_width + self.solution.feature_dim
        )
        return {
            "architecture": "elu_plus_one_causal_linear_attention",
            "target_parameters": self.solution.target_parameters,
            "trainable_parameters": self.count_parameters(),
            "parameter_error_pct": self.solution.relative_error_pct,
            "solution": self.solution.to_dict(),
            "tied_input_output_embedding": True,
            "runtime_state_elements_per_sequence": state_elements,
            "runtime_state_bytes_per_sequence_float32": state_elements * 4,
            "activation_checkpoint": {
                "enabled_by_default": self.activation_checkpoint_chunk_size is not None,
                "chunk_size_tokens": self.activation_checkpoint_chunk_size,
                "context_chunks": (
                    (self.solution.context_length + self.activation_checkpoint_chunk_size - 1)
                    // self.activation_checkpoint_chunk_size
                    if self.activation_checkpoint_chunk_size is not None
                    else self.solution.context_length
                ),
                "recurrent_boundary_bytes_per_sequence_float32": (
                    (
                        (self.solution.context_length + self.activation_checkpoint_chunk_size - 1)
                        // self.activation_checkpoint_chunk_size
                    )
                    if self.activation_checkpoint_chunk_size is not None
                    else self.solution.context_length
                ) * state_elements * 4,
                "note": (
                    "Analytic checkpoint-boundary state estimate; excludes hidden chunk inputs, "
                    "other activations, gradients, optimizer state, and temporary buffers."
                ),
            },
            "causal": True,
            "position_mechanism": "none",
            "parameters": [
                {"name": name, "shape": list(parameter.shape), "numel": parameter.numel()}
                for name, parameter in self.named_parameters()
            ],
        }

    def forward(
        self,
        input_ids: Tensor,
        state: LinearAttentionState | None = None,
        *,
        return_state: bool = False,
    ) -> Tensor | tuple[Tensor, LinearAttentionState]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be torch.long with shape [batch, sequence]")
        if input_ids.numel() and (
            bool((input_ids < 0).any()) or bool((input_ids >= VOCAB_SIZE).any())
        ):
            raise ValueError("byte IDs must be in [0, 255]")

        batch_size, sequence_length = input_ids.shape
        current_state = self.initial_state(batch_size) if state is None else state
        self._validate_state(current_state, batch_size)
        hidden = self.embedding(input_ids) * 0.02
        next_layer_states = []
        use_checkpoint = (
            self.training
            and torch.is_grad_enabled()
            and self.activation_checkpoint_chunk_size is not None
        )
        chunk_size = self.activation_checkpoint_chunk_size or max(sequence_length, 1)

        # Layer-wise chunk scans preserve the same causal recurrence while
        # retaining only chunk-boundary recurrent states for backward replay.
        for block, layer_state in zip(self.blocks, current_state.layers, strict=True):
            chunk_outputs = []
            accumulator = layer_state.accumulator
            normalizer = layer_state.normalizer
            for start in range(0, sequence_length, chunk_size):
                chunk = hidden[:, start : start + chunk_size, :]
                if use_checkpoint:
                    chunk_output, accumulator, normalizer = checkpoint(
                        block.scan_chunk,
                        chunk,
                        accumulator,
                        normalizer,
                        use_reentrant=False,
                    )
                else:
                    chunk_output, accumulator, normalizer = block.scan_chunk(
                        chunk, accumulator, normalizer
                    )
                chunk_outputs.append(chunk_output)
            if chunk_outputs:
                hidden = torch.cat(chunk_outputs, dim=1)
            next_layer_states.append(LinearAttentionLayerState(accumulator, normalizer))

        current_state = LinearAttentionState(tuple(next_layer_states))
        logits = self.output_norm(hidden) @ self.embedding.weight.t()
        return (logits, current_state) if return_state else logits
