"""Family-native 10M diagonal state-space reference compiler.

The s4_like label denotes a diagonal recurrent SSM reference design, not an
exact reproduction of S4, S5, or Mamba.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

VOCAB_SIZE = 256
TARGET_PARAMETERS = 10_000_000


class UnsupportedSSMCandidateError(ValueError):
    """Raised when a candidate mechanism has no faithful implementation."""


@dataclass(frozen=True)
class SSMSolution:
    target_parameters: int
    tolerance_pct: float
    trainable_parameters_formula: int
    relative_error_pct: float
    hidden_width: int
    state_dim: int
    depth: int
    conv_kernel: int
    context_length: int
    scan_algorithm: str
    dt_parameterization: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ssm_parameter_count(width: int, state_dim: int, depth: int, conv_kernel: int) -> int:
    """Count tied-byte-embedding diagonal SSM parameters."""
    if min(width, state_dim, depth, conv_kernel) <= 0:
        raise ValueError("width, state_dim, depth, and conv_kernel must be positive")
    embedding = VOCAB_SIZE * width
    outer_norm = 2 * width
    per_layer = (
        2 * width * width
        + 3 * width * state_dim
        + (6 + conv_kernel) * width
    )
    return embedding + outer_norm + depth * per_layer


def solve_ssm_budget(
    candidate: dict[str, Any],
    *,
    max_hidden_width: int = 4096,
) -> SSMSolution:
    if candidate.get("family") != "state_space":
        raise UnsupportedSSMCandidateError("candidate family must be state_space")
    factors = candidate.get("factors", {})
    supported = {
        "ssm_variant": "s4_like",
        "scan_algorithm": "chunked_sequential",
        "dt_parameterization": "fixed_dt",
    }
    unsupported = [
        f"{key}={factors.get(key)!r} is unsupported; this compiler requires {expected!r}"
        for key, expected in supported.items()
        if factors.get(key) != expected
    ]
    if unsupported:
        # Report every unsupported axis so callers can diagnose a candidate
        # without relying on validation-order-dependent first-error behavior.
        raise UnsupportedSSMCandidateError("; ".join(unsupported))
    state_dim = int(factors.get("state_dim", 0))
    depth = int(factors.get("depth", 0))
    conv_kernel = int(factors.get("conv_kernel", 0))
    context_length = int(factors.get("context", 0))
    target = int(candidate.get("parameter_target", TARGET_PARAMETERS))
    tolerance_pct = float(candidate.get("parameter_tolerance_pct", 1.0))
    if min(state_dim, depth, conv_kernel, context_length, target) <= 0:
        raise ValueError("SSM dimensions, context, and parameter target must be positive")
    if tolerance_pct < 0:
        raise ValueError("parameter tolerance must be non-negative")

    best: tuple[float, int, int] | None = None
    for width in range(64, max_hidden_width + 1):
        count = ssm_parameter_count(width, state_dim, depth, conv_kernel)
        error = abs(count - target) / target
        if best is None or error < best[0]:
            best = (error, width, count)
    assert best is not None
    error, width, count = best
    if error > tolerance_pct / 100:
        raise ValueError(
            f"no integer SSM width fits {target:,} parameters within {tolerance_pct:.3f}%"
        )
    return SSMSolution(
        target_parameters=target,
        tolerance_pct=tolerance_pct,
        trainable_parameters_formula=count,
        relative_error_pct=100 * error,
        hidden_width=width,
        state_dim=state_dim,
        depth=depth,
        conv_kernel=conv_kernel,
        context_length=context_length,
        scan_algorithm=supported["scan_algorithm"],
        dt_parameterization=supported["dt_parameterization"],
    )


class _SSMBlock(nn.Module):
    def __init__(self, solution: SSMSolution) -> None:
        super().__init__()
        width, state_dim = solution.hidden_width, solution.state_dim
        self.norm = nn.LayerNorm(width)
        self.in_proj = nn.Linear(width, width)
        self.conv_kernel = solution.conv_kernel
        self.conv_weight = nn.Parameter(torch.empty(width, 1, self.conv_kernel))
        self.conv_bias = nn.Parameter(torch.zeros(width))
        nn.init.kaiming_uniform_(self.conv_weight, a=math.sqrt(5))
        self.log_a = nn.Parameter(torch.full((width, state_dim), -2.0))
        self.b = nn.Parameter(torch.randn(width, state_dim) / math.sqrt(state_dim))
        self.c = nn.Parameter(torch.randn(width, state_dim) / math.sqrt(state_dim))
        self.skip = nn.Parameter(torch.ones(width))
        self.out_proj = nn.Linear(width, width)

    def forward(self, x: Tensor, *, chunk_size: int = 128) -> Tensor:
        batch, length, width = x.shape
        u = self.in_proj(self.norm(x)).transpose(1, 2)
        u = F.pad(u, (self.conv_kernel - 1, 0))
        u = F.conv1d(
            u,
            self.conv_weight,
            self.conv_bias,
            groups=width,
        ).transpose(1, 2)
        u = F.silu(u)

        decay = torch.exp(-F.softplus(self.log_a)).unsqueeze(0)
        state = u.new_zeros((batch, width, self.log_a.shape[-1]))
        outputs: list[Tensor] = []
        for chunk_start in range(0, length, chunk_size):
            chunk = u[:, chunk_start : chunk_start + chunk_size]
            chunk_outputs: list[Tensor] = []
            for token in chunk.unbind(dim=1):
                state = decay * state + token.unsqueeze(-1) * self.b.unsqueeze(0)
                value = (state * self.c.unsqueeze(0)).sum(dim=-1)
                chunk_outputs.append(value + self.skip * token)
            outputs.extend(chunk_outputs)
        y = torch.stack(outputs, dim=1) if outputs else u
        return x + self.out_proj(y)


class DiagonalSSMFamilyModel(nn.Module):
    def __init__(self, candidate: dict[str, Any]) -> None:
        super().__init__()
        self.candidate_id = candidate.get("candidate_id", "unnamed")
        self.solution = solve_ssm_budget(candidate)
        self.embedding = nn.Embedding(VOCAB_SIZE, self.solution.hidden_width)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [_SSMBlock(self.solution) for _ in range(self.solution.depth)]
        )
        self.final_norm = nn.LayerNorm(self.solution.hidden_width)

    def forward(self, input_ids: Tensor) -> Tensor:
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return F.linear(x, self.embedding.weight)

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def parameter_manifest(self) -> dict[str, Any]:
        actual = self.count_parameters()
        formula = self.solution.trainable_parameters_formula
        if actual != formula:
            raise RuntimeError(f"parameter formula mismatch: formula={formula}, actual={actual}")
        return {
            "candidate_id": self.candidate_id,
            "trainable_parameters": actual,
            "solution": self.solution.to_dict(),
            "tied_input_output_embedding": True,
            "implementation": "diagonal_ssm_chunked_sequential_fixed_dt_reference_v1",
            "reproduction_claim": "s4_like reference design; not an exact S4/S5/Mamba reproduction",
        }
