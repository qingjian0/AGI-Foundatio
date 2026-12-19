"""Family-native 10M Transformer compiler and parameter-budget solver."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

VOCAB_SIZE = 256
DEFAULT_TARGET_PARAMETERS = 10_000_000


class UnsupportedCandidateError(ValueError):
    """Raised when a factor combination has no faithful implementation."""


@dataclass(frozen=True)
class TransformerBudgetSolution:
    target_parameters: int
    tolerance_pct: float
    trainable_parameters_formula: int
    relative_error_pct: float
    hidden_width: int
    feed_forward_width: int
    layer_count: int
    head_count: int
    head_dim: int
    rotary_dim: int
    context_length: int
    norm_type: str
    attention_impl: str
    position_impl: str
    expansion_ratio_target: float
    expansion_ratio_actual: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def transformer_parameter_count(
    hidden_width: int,
    feed_forward_width: int,
    layer_count: int,
    norm_type: str,
) -> int:
    """Count tied-byte-embedding pre-norm Transformer trainable scalars.

    Each layer has QKV + attention output + two FFN projections with biases,
    plus two affine pre-norms. The model has input/output norms and a tied
    256-token embedding/output matrix.
    """
    if min(hidden_width, feed_forward_width, layer_count) <= 0:
        raise ValueError("widths and layer_count must be positive")
    if norm_type not in {"rmsnorm", "layernorm"}:
        raise ValueError(f"unsupported norm type: {norm_type}")

    outer_norm_parameters = 2 * hidden_width
    if norm_type == "layernorm":
        outer_norm_parameters *= 2

    per_layer = (
        4 * hidden_width * hidden_width
        + 2 * hidden_width * feed_forward_width
        + feed_forward_width
        + 9 * hidden_width
    )
    return VOCAB_SIZE * hidden_width + outer_norm_parameters + layer_count * per_layer


def _head_count_for_width(hidden_width: int) -> int | None:
    possible = [
        heads
        for heads in range(1, min(32, hidden_width) + 1)
        if hidden_width % heads == 0 and 32 <= hidden_width // heads <= 128
    ]
    if not possible:
        return None
    return min(possible, key=lambda heads: (abs(hidden_width // heads - 64), -heads))


def solve_transformer_budget(
    candidate: dict[str, Any],
    *,
    max_hidden_width: int = 2048,
) -> TransformerBudgetSolution:
    """Solve integer hidden/FFN widths for a supported Transformer candidate.

    The search preserves the candidate's family-native mechanism choices.
    Unsupported attention or position mechanisms are rejected, never mapped
    onto dense attention or RoPE as a silent fallback.
    """
    if candidate.get("family") != "transformer":
        raise UnsupportedCandidateError("candidate family must be transformer")

    factors = candidate.get("factors", {})
    attention = factors.get("attention")
    position = factors.get("position")
    norm_type = factors.get("norm")
    if attention != "full_mha":
        raise UnsupportedCandidateError(
            f"attention implementation {attention!r} is not implemented by this compiler"
        )
    if position != "rope":
        raise UnsupportedCandidateError(
            f"position implementation {position!r} is not implemented by this compiler"
        )
    if norm_type not in {"rmsnorm", "layernorm"}:
        raise UnsupportedCandidateError(f"norm implementation {norm_type!r} is unsupported")

    layer_count = int(factors.get("depth", 0))
    context_length = int(factors.get("context", 0))
    expansion_ratio = float(factors.get("inner_expansion_ratio", 0))
    target_parameters = int(candidate.get("parameter_target", DEFAULT_TARGET_PARAMETERS))
    tolerance_pct = float(candidate.get("parameter_tolerance_pct", 1.0))
    if layer_count <= 0 or context_length <= 0 or expansion_ratio <= 0:
        raise ValueError("candidate depth, context, and expansion ratio must be positive")
    if target_parameters <= 0 or tolerance_pct < 0:
        raise ValueError("parameter target must be positive and tolerance non-negative")

    tolerance = tolerance_pct / 100.0
    best: tuple[tuple[float, float, int, int, int], int, int, int, int] | None = None

    for hidden_width in range(128, max_hidden_width + 1):
        head_count = _head_count_for_width(hidden_width)
        if head_count is None:
            continue

        center = round(hidden_width * expansion_ratio)
        radius = max(2, math.ceil(center * 0.10))
        lower = max(1, center - radius)
        upper = center + radius
        head_dim = hidden_width // head_count

        for feed_forward_width in range(lower, upper + 1):
            parameter_count = transformer_parameter_count(
                hidden_width,
                feed_forward_width,
                layer_count,
                norm_type,
            )
            relative_error = abs(parameter_count - target_parameters) / target_parameters
            if relative_error > tolerance:
                continue

            score = (
                abs(feed_forward_width / hidden_width - expansion_ratio),
                relative_error,
                abs(head_dim - 64),
                hidden_width,
                feed_forward_width,
            )
            if best is None or score < best[0]:
                best = (
                    score,
                    hidden_width,
                    feed_forward_width,
                    parameter_count,
                    head_count,
                )

    if best is None:
        raise ValueError(
            f"no integer Transformer dimensions fit {target_parameters:,} parameters "
            f"within {tolerance_pct:.3f}%"
        )

    _, hidden_width, feed_forward_width, parameter_count, head_count = best
    head_dim = hidden_width // head_count
    return TransformerBudgetSolution(
        target_parameters=target_parameters,
        tolerance_pct=tolerance_pct,
        trainable_parameters_formula=parameter_count,
        relative_error_pct=100.0 * abs(parameter_count - target_parameters) / target_parameters,
        hidden_width=hidden_width,
        feed_forward_width=feed_forward_width,
        layer_count=layer_count,
        head_count=head_count,
        head_dim=head_dim,
        rotary_dim=head_dim - head_dim % 2,
        context_length=context_length,
        norm_type=norm_type,
        attention_impl=attention,
        position_impl=position,
        expansion_ratio_target=expansion_ratio,
        expansion_ratio_actual=feed_forward_width / hidden_width,
    )


class _RMSNorm(nn.Module):
    """RMS normalization with a learned scale and no bias."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return x * scale.to(x.dtype) * self.weight


class _AffineRMSNorm(nn.Module):
    """RMS normalization with a learned scale and bias."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return x * scale.to(x.dtype) * self.weight + self.bias


def _make_norm(width: int, norm_type: str, *, outer: bool = False) -> nn.Module:
    if norm_type == "layernorm":
        return nn.LayerNorm(width)
    if norm_type == "rmsnorm":
        return _RMSNorm(width) if outer else _AffineRMSNorm(width)
    raise ValueError(f"unsupported norm type: {norm_type}")


class _TransformerBlock(nn.Module):
    def __init__(self, solution: TransformerBudgetSolution) -> None:
        super().__init__()
        width = solution.hidden_width
        self.head_count = solution.head_count
        self.head_dim = solution.head_dim
        self.rotary_dim = solution.rotary_dim
        self.attention_norm = _make_norm(width, solution.norm_type)
        self.qkv = nn.Linear(width, 3 * width, bias=True)
        self.attention_output = nn.Linear(width, width, bias=True)
        self.feed_forward_norm = _make_norm(width, solution.norm_type)
        self.feed_forward_up = nn.Linear(width, solution.feed_forward_width, bias=True)
        self.feed_forward_down = nn.Linear(solution.feed_forward_width, width, bias=True)

    def _apply_rope(self, x: Tensor) -> Tensor:
        rotary_dim = self.rotary_dim
        if rotary_dim == 0 or x.shape[-2] == 0:
            return x

        length = x.shape[-2]
        inv_freq = torch.exp(
            torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32)
            * (-math.log(10_000.0) / rotary_dim)
        )
        positions = torch.arange(length, device=x.device, dtype=torch.float32)
        angles = positions[:, None] * inv_freq[None, :]
        cos = angles.cos().to(x.dtype)[None, None, :, :]
        sin = angles.sin().to(x.dtype)[None, None, :, :]
        paired = x[..., :rotary_dim].reshape(
            *x.shape[:-1],
            rotary_dim // 2,
            2,
        )
        even, odd = paired.unbind(dim=-1)
        rotated = torch.stack(
            (even * cos - odd * sin, even * sin + odd * cos),
            dim=-1,
        ).flatten(-2)
        if rotary_dim == x.shape[-1]:
            return rotated
        return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)

    def forward(self, hidden: Tensor) -> Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(self.attention_norm(hidden))
        qkv = qkv.view(
            batch,
            length,
            3,
            self.head_count,
            self.head_dim,
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)
        query = self._apply_rope(query)
        key = self._apply_rope(key)

        scores = (query @ key.transpose(-2, -1)) * (self.head_dim**-0.5)
        future = torch.triu(
            torch.ones((length, length), device=hidden.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(future, torch.finfo(scores.dtype).min)
        attended = torch.softmax(scores, dim=-1) @ value
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)

        hidden = hidden + self.attention_output(attended)
        feed_forward = self.feed_forward_up(self.feed_forward_norm(hidden))
        return hidden + self.feed_forward_down(F.silu(feed_forward))


class TransformerFamilyModel(nn.Module):
    """PyTorch model compiled from one supported family-native candidate."""

    def __init__(self, candidate: dict[str, Any]) -> None:
        super().__init__()
        self.candidate_id = str(candidate.get("candidate_id", "unnamed"))
        self.factors = dict(candidate.get("factors", {}))
        self.solution = solve_transformer_budget(candidate)
        width = self.solution.hidden_width
        self.context_length = self.solution.context_length
        self.embedding = nn.Embedding(VOCAB_SIZE, width)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.input_norm = _make_norm(width, self.solution.norm_type, outer=True)
        self.blocks = nn.ModuleList(
            _TransformerBlock(self.solution)
            for _ in range(self.solution.layer_count)
        )
        self.output_norm = _make_norm(width, self.solution.norm_type, outer=True)
        actual = self.count_parameters()
        expected = self.solution.trainable_parameters_formula
        if actual != expected:
            raise RuntimeError(
                f"formula/PyTorch parameter mismatch: formula={expected:,}, actual={actual:,}"
            )
        if actual > self.solution.target_parameters * (1 + self.solution.tolerance_pct / 100):
            raise RuntimeError("compiled model exceeds its parameter tolerance")
        if actual < self.solution.target_parameters * (1 - self.solution.tolerance_pct / 100):
            raise RuntimeError("compiled model is below its parameter tolerance")

    def count_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def parameter_manifest(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "architecture": "family_native_causal_transformer",
            "tied_input_output_embedding": True,
            "trainable_parameters": self.count_parameters(),
            "solution": self.solution.to_dict(),
            "parameters": [
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "numel": parameter.numel(),
                }
                for name, parameter in self.named_parameters()
            ],
        }

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be torch.long with shape [batch, sequence]")
        if input_ids.numel() and (
            input_ids.min() < 0 or input_ids.max() >= VOCAB_SIZE
        ):
            raise ValueError("byte IDs must be in [0, 255]")
        if input_ids.shape[1] > self.context_length:
            raise ValueError(
                f"sequence length {input_ids.shape[1]} exceeds context {self.context_length}"
            )
        batch, length = input_ids.shape
        if length == 0:
            return self.embedding.weight.new_empty((batch, 0, VOCAB_SIZE))

        # Keep the residual stream at the initialized embedding scale; the
        # block-local norms handle attention and feed-forward normalization.
        hidden = self.input_norm(self.embedding(input_ids)) * 0.02
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.output_norm(hidden)
        return hidden @ self.embedding.weight.transpose(0, 1)
