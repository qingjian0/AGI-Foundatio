"""Family-native 10M RWKV-inspired matrix-state recurrent compiler.

This is a compact research reference for F10-RWKV-003. It is not an exact
RWKV-4/5/6/7 implementation or checkpoint reproduction.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

VOCAB_SIZE = 256
DEFAULT_TARGET_PARAMETERS = 10_000_000


class UnsupportedRWKVCandidateError(ValueError):
    """Raised when a candidate mechanism has no faithful implementation."""


@dataclass(frozen=True)
class RWKVBudgetSolution:
    target_parameters: int
    tolerance_pct: float
    trainable_parameters_formula: int
    relative_error_pct: float
    hidden_width: int
    feed_forward_width: int
    layer_count: int
    head_count: int
    head_size: int
    time_mix: str
    channel_mix: str
    decay_parameterization: str
    tied_embeddings: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RWKVLayerState:
    time_shift: Tensor
    wkv: Tensor
    channel_shift: Tensor


@dataclass(frozen=True)
class RWKVState:
    layers: tuple[RWKVLayerState, ...]


def rwkv_parameter_count(
    hidden_width: int,
    feed_forward_width: int,
    layer_count: int,
    head_size: int,
) -> int:
    """Count all trainable scalars for the tied-byte-embedding reference.

    Each block has six C->C time-mix/decay/output linears, two LayerNorms,
    four time-mix vectors, time_first and decay_base vectors; its channel
    mixer has C->F, F->C and C->C linears plus two shift vectors.
    """
    if min(hidden_width, feed_forward_width, layer_count, head_size) <= 0:
        raise ValueError("all dimensions must be positive")
    if hidden_width % head_size:
        raise ValueError("hidden_width must be divisible by head_size")

    width = hidden_width
    time_path = (
        6 * width * width
        + 14 * width
    )
    channel_path = (
        width * width
        + 2 * width * feed_forward_width
        + feed_forward_width
        + 6 * width
    )
    embedding_and_final_norm = VOCAB_SIZE * width + 2 * width
    return embedding_and_final_norm + layer_count * (time_path + channel_path)


def solve_rwkv_budget(
    candidate: dict[str, Any],
    *,
    max_hidden_width: int = 2048,
) -> RWKVBudgetSolution:
    """Solve integer dimensions while preserving the candidate mechanisms."""
    if candidate.get("family") != "rwkv":
        raise UnsupportedRWKVCandidateError("candidate family must be rwkv")

    factors = candidate.get("factors", {})
    expected = {
        "time_mix": "time_decay",
        "channel_mix": "squared_relu_mlp",
        "decay_parameterization": "input_conditioned",
    }
    unsupported = [
        f"{key}={factors.get(key)!r} is unsupported; this compiler requires {value!r}"
        for key, value in expected.items()
        if factors.get(key) != value
    ]
    if unsupported:
        raise UnsupportedRWKVCandidateError("; ".join(unsupported))

    head_size = int(factors.get("head_size", 0))
    layer_count = int(factors.get("depth", 0))
    target = int(candidate.get("parameter_target", DEFAULT_TARGET_PARAMETERS))
    tolerance_pct = float(candidate.get("parameter_tolerance_pct", 1.0))
    if min(head_size, layer_count, target) <= 0 or tolerance_pct < 0:
        raise ValueError("head_size, depth, target must be positive and tolerance non-negative")

    best: tuple[tuple[float, float, int, int], int, int, int, int] | None = None
    for width in range(head_size, max_hidden_width + 1, head_size):
        # Keep the channel expansion in a practical range; this avoids a
        # deceptively narrow model with an enormous single MLP projection.
        for ffn_width in range(width, 4 * width + 1):
            count = rwkv_parameter_count(width, ffn_width, layer_count, head_size)
            error = abs(count - target) / target
            if error > tolerance_pct / 100:
                continue
            score = (error, abs(ffn_width / width - 2.0), width, ffn_width)
            if best is None or score < best[0]:
                best = (score, width, ffn_width, count, width // head_size)

    if best is None:
        raise ValueError(
            f"no RWKV dimensions fit {target:,} parameters within {tolerance_pct:.3f}%"
        )

    _, width, ffn_width, count, head_count = best
    return RWKVBudgetSolution(
        target_parameters=target,
        tolerance_pct=tolerance_pct,
        trainable_parameters_formula=count,
        relative_error_pct=100.0 * abs(count - target) / target,
        hidden_width=width,
        feed_forward_width=ffn_width,
        layer_count=layer_count,
        head_count=head_count,
        head_size=head_size,
        time_mix=expected["time_mix"],
        channel_mix=expected["channel_mix"],
        decay_parameterization=expected["decay_parameterization"],
        tied_embeddings=True,
    )


class _RWKVBlock(nn.Module):
    def __init__(self, solution: RWKVBudgetSolution) -> None:
        super().__init__()
        width = solution.hidden_width
        ffn = solution.feed_forward_width
        heads = solution.head_count
        head_size = solution.head_size

        self.width = width
        self.heads = heads
        self.head_size = head_size
        self.time_norm = nn.LayerNorm(width)
        self.channel_norm = nn.LayerNorm(width)

        self.time_mix_r = nn.Parameter(torch.zeros(width))
        self.time_mix_k = nn.Parameter(torch.zeros(width))
        self.time_mix_v = nn.Parameter(torch.zeros(width))
        self.time_mix_g = nn.Parameter(torch.zeros(width))
        self.receptance = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.decay_projection = nn.Linear(width, width)
        self.time_output = nn.Linear(width, width)
        self.time_first = nn.Parameter(torch.zeros(heads, head_size))
        self.decay_base = nn.Parameter(torch.full((heads, head_size), -1.0))

        self.channel_mix_k = nn.Parameter(torch.zeros(width))
        self.channel_mix_r = nn.Parameter(torch.zeros(width))
        self.channel_key = nn.Linear(width, ffn)
        self.channel_value = nn.Linear(ffn, width)
        self.channel_receptance = nn.Linear(width, width)

    def initial_state(
        self, batch_size: int, *, device: torch.device, dtype: torch.dtype
    ) -> RWKVLayerState:
        return RWKVLayerState(
            time_shift=torch.zeros(batch_size, self.width, device=device, dtype=dtype),
            wkv=torch.zeros(
                batch_size, self.heads, self.head_size, self.head_size,
                device=device, dtype=dtype,
            ),
            channel_shift=torch.zeros(batch_size, self.width, device=device, dtype=dtype),
        )

    def _decay_values(self, shifted_input: Tensor) -> Tensor:
        """Return finite, strictly bounded input-conditioned decay per head channel."""
        shape = (*shifted_input.shape[:-1], self.heads, self.head_size)
        logits = self.decay_base + self.decay_projection(shifted_input).view(shape)
        logits = logits.clamp(min=-5.0, max=3.0)
        return torch.exp(-torch.exp(logits))

    @staticmethod
    def _scan_chunk(
        receptance: Tensor,
        key: Tensor,
        value: Tensor,
        gate: Tensor,
        decay: Tensor,
        state: Tensor,
        time_first: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Scan a short sequence chunk while carrying the matrix-valued WKV state."""
        outputs: list[Tensor] = []
        scale = math.sqrt(key.shape[-1])
        first = time_first.unsqueeze(0).unsqueeze(-1)
        for position in range(key.shape[1]):
            kv = (
                key[:, position].unsqueeze(-1)
                * value[:, position].unsqueeze(-2)
            ) / scale
            read_state = state + first * kv
            output = torch.einsum(
                "bhd,bhdv->bhv", receptance[:, position], read_state
            )
            outputs.append(F.silu(gate[:, position]) * output)
            state = decay[:, position].unsqueeze(-1) * state + kv
        return torch.stack(outputs, dim=1), state

    def forward_sequence(
        self,
        x: Tensor,
        state: RWKVLayerState,
        *,
        chunk_size: int = 128,
        activation_checkpoint: bool = True,
    ) -> tuple[Tensor, RWKVLayerState]:
        """Vectorize per-token projections and checkpoint the recurrent WKV scan."""
        if x.ndim != 3:
            raise ValueError("sequence input must have shape [batch, sequence, width]")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        batch, length, _ = x.shape
        time_input = self.time_norm(x)
        previous = torch.cat(
            (state.time_shift.unsqueeze(1), time_input[:, :-1]), dim=1
        )

        mix_r = torch.sigmoid(self.time_mix_r)
        mix_k = torch.sigmoid(self.time_mix_k)
        mix_v = torch.sigmoid(self.time_mix_v)
        mix_g = torch.sigmoid(self.time_mix_g)
        xr = time_input * mix_r + previous * (1.0 - mix_r)
        xk = time_input * mix_k + previous * (1.0 - mix_k)
        xv = time_input * mix_v + previous * (1.0 - mix_v)
        xg = time_input * mix_g + previous * (1.0 - mix_g)

        shape = (batch, length, self.heads, self.head_size)
        receptance = self.receptance(xr).view(shape)
        key = torch.tanh(self.key(xk).view(shape))
        value = self.value(xv).view(shape)
        gate = self.gate(xg).view(shape)
        decay = self._decay_values(xg)

        wkv_state = state.wkv
        output_chunks: list[Tensor] = []
        use_checkpoint = (
            activation_checkpoint and self.training and torch.is_grad_enabled()
        )
        for start in range(0, length, chunk_size):
            stop = min(start + chunk_size, length)
            scan_args = (
                receptance[:, start:stop],
                key[:, start:stop],
                value[:, start:stop],
                gate[:, start:stop],
                decay[:, start:stop],
                wkv_state,
                self.time_first,
            )
            if use_checkpoint:
                chunk_output, wkv_state = checkpoint(
                    self._scan_chunk, *scan_args, use_reentrant=False
                )
            else:
                chunk_output, wkv_state = self._scan_chunk(*scan_args)
            output_chunks.append(chunk_output)

        time_context = torch.cat(output_chunks, dim=1)
        x = x + self.time_output(time_context.reshape(batch, length, self.width))

        channel_input = self.channel_norm(x)
        previous_channel = torch.cat(
            (state.channel_shift.unsqueeze(1), channel_input[:, :-1]), dim=1
        )
        mix_k = torch.sigmoid(self.channel_mix_k)
        mix_r = torch.sigmoid(self.channel_mix_r)
        channel_k = channel_input * mix_k + previous_channel * (1.0 - mix_k)
        channel_r = channel_input * mix_r + previous_channel * (1.0 - mix_r)
        hidden = F.relu(self.channel_key(channel_k)).square()
        channel_value = self.channel_value(hidden)
        channel_gate = torch.sigmoid(self.channel_receptance(channel_r))
        x = x + channel_gate * channel_value

        next_state = RWKVLayerState(
            time_shift=time_input[:, -1],
            wkv=wkv_state,
            channel_shift=channel_input[:, -1],
        )
        return x, next_state

    def step(self, x: Tensor, state: RWKVLayerState) -> tuple[Tensor, RWKVLayerState]:
        batch = x.shape[0]
        time_input = self.time_norm(x)
        previous = state.time_shift
        xr = time_input * torch.sigmoid(self.time_mix_r) + previous * (
            1.0 - torch.sigmoid(self.time_mix_r)
        )
        xk = time_input * torch.sigmoid(self.time_mix_k) + previous * (
            1.0 - torch.sigmoid(self.time_mix_k)
        )
        xv = time_input * torch.sigmoid(self.time_mix_v) + previous * (
            1.0 - torch.sigmoid(self.time_mix_v)
        )
        xg = time_input * torch.sigmoid(self.time_mix_g) + previous * (
            1.0 - torch.sigmoid(self.time_mix_g)
        )

        shape = (batch, self.heads, self.head_size)
        receptance = self.receptance(xr).view(shape)
        key = torch.tanh(self.key(xk).view(shape))
        value = self.value(xv).view(shape)
        gate = self.gate(xg).view(shape)

        # Rows of the matrix-valued K^T V state decay independently.
        # The bounded double-exponential keeps every decay in (0, 1).
        decay = self._decay_values(xg)
        kv = (
            key.unsqueeze(-1) * value.unsqueeze(-2)
        ) / math.sqrt(self.head_size)
        read_state = state.wkv + self.time_first.unsqueeze(0).unsqueeze(-1) * kv
        time_output = torch.einsum("bhd,bhdv->bhv", receptance, read_state)
        next_wkv = decay.unsqueeze(-1) * state.wkv + kv
        time_output = F.silu(gate) * time_output
        x = x + self.time_output(time_output.reshape(batch, self.width))

        channel_input = self.channel_norm(x)
        previous_channel = state.channel_shift
        mix_k = torch.sigmoid(self.channel_mix_k)
        mix_r = torch.sigmoid(self.channel_mix_r)
        channel_k = channel_input * mix_k + previous_channel * (1.0 - mix_k)
        channel_r = channel_input * mix_r + previous_channel * (1.0 - mix_r)
        hidden = F.relu(self.channel_key(channel_k)).square()
        channel_value = self.channel_value(hidden)
        channel_gate = torch.sigmoid(self.channel_receptance(channel_r))
        x = x + channel_gate * channel_value

        next_state = RWKVLayerState(
            time_shift=time_input,
            wkv=next_wkv,
            channel_shift=channel_input,
        )
        return x, next_state


class RWKVFamilyModel(nn.Module):
    """Sequence-vectorized RWKV-inspired model with explicit recurrent state."""

    def __init__(
        self,
        candidate: dict[str, Any],
        *,
        activation_checkpoint_chunk_size: int | None = 128,
    ) -> None:
        super().__init__()
        if activation_checkpoint_chunk_size is not None and activation_checkpoint_chunk_size < 1:
            raise ValueError("activation_checkpoint_chunk_size must be positive or None")
        self.activation_checkpoint_chunk_size = activation_checkpoint_chunk_size
        self.candidate_id = candidate.get("candidate_id", "unnamed")
        self.solution = solve_rwkv_budget(candidate)
        width = self.solution.hidden_width
        self.embedding = nn.Embedding(VOCAB_SIZE, width)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [_RWKVBlock(self.solution) for _ in range(self.solution.layer_count)]
        )
        self.final_norm = nn.LayerNorm(width)

    def initial_state(self, batch_size: int) -> RWKVState:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        weight = self.embedding.weight
        return RWKVState(tuple(
            block.initial_state(
                batch_size, device=weight.device, dtype=weight.dtype
            )
            for block in self.blocks
        ))

    def forward(
        self,
        input_ids: Tensor,
        state: RWKVState | None = None,
        *,
        return_state: bool = False,
    ) -> Tensor | tuple[Tensor, RWKVState]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] <= 0:
            raise ValueError("sequence length must be positive")
        if state is None:
            state = self.initial_state(input_ids.shape[0])
        if len(state.layers) != len(self.blocks):
            raise ValueError("state layer count does not match model depth")
        if any(layer.time_shift.shape[0] != input_ids.shape[0] for layer in state.layers):
            raise ValueError("state batch size does not match input batch size")

        x = self.embedding(input_ids)
        next_layers: list[RWKVLayerState] = []
        chunk_size = self.activation_checkpoint_chunk_size or 128
        use_checkpoint = self.activation_checkpoint_chunk_size is not None
        for block, layer_state in zip(self.blocks, state.layers):
            x, next_state = block.forward_sequence(
                x,
                layer_state,
                chunk_size=chunk_size,
                activation_checkpoint=use_checkpoint,
            )
            next_layers.append(next_state)
        current_state = RWKVState(tuple(next_layers))
        result = F.linear(self.final_norm(x), self.embedding.weight)
        if return_state:
            return result, current_state
        return result

    def count_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def parameter_manifest(self) -> dict[str, Any]:
        actual = self.count_parameters()
        solution = self.solution
        if actual != solution.trainable_parameters_formula:
            raise RuntimeError(
                f"parameter formula mismatch: formula={solution.trainable_parameters_formula}, actual={actual}"
            )
        state_elements = solution.layer_count * (
            2 * solution.hidden_width
            + solution.head_count * solution.head_size * solution.head_size
        )
        return {
            "candidate_id": self.candidate_id,
            "trainable_parameters": actual,
            "solution": solution.to_dict(),
            "tied_input_output_embedding": True,
            "state_elements_per_sequence": state_elements,
            "state_bytes_per_sequence_float32": state_elements * 4,
            "activation_checkpoint": {
                "enabled_by_default": self.activation_checkpoint_chunk_size is not None,
                "chunk_size_tokens": self.activation_checkpoint_chunk_size,
            },
            "execution": "sequence_vectorized_projections_chunked_recurrent_wkv_scan",
            "implementation": "rwkv_inspired_matrix_wkv_input_conditioned_decay_reference_v2",
            "reproduction_claim": "RWKV-inspired research variant; not an exact RWKV-4/5/6/7 reproduction",
        }
