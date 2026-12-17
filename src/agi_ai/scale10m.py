"""Exact 10M-parameter recurrent and episodic-memory architecture prototypes.

These are scaled research prototypes derived from the repository's exact-budget
Foundation A/B designs. They are architecture-validation models, not trained
checkpoints or claims of general intelligence.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

VOCAB_SIZE = 256
TARGET_PARAMETERS = 10_000_000

RECURRENT10M_WIDTH = 2_500
RECURRENT10M_RANK = 1_872

MEMORY10M_WIDTH = 2_500
MEMORY10M_KEY_DIM = 622
MEMORY10M_CAPACITY = 128


class Recurrent10M(nn.Module):
    """Tied byte embedding/output with a low-rank recurrent state update."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, RECURRENT10M_WIDTH)
        self.recurrent_down = nn.Parameter(torch.empty(RECURRENT10M_RANK, RECURRENT10M_WIDTH))
        self.recurrent_up = nn.Parameter(torch.empty(RECURRENT10M_WIDTH, RECURRENT10M_RANK))
        self.reset_parameters()
        self._assert_budget()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.recurrent_down)
        nn.init.xavier_uniform_(self.recurrent_up)

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _assert_budget(self) -> None:
        actual = self.count_parameters()
        if actual != TARGET_PARAMETERS:
            raise RuntimeError(f"Recurrent10M has {actual:,} parameters, expected {TARGET_PARAMETERS:,}")

    def parameter_manifest(self) -> dict[str, Any]:
        return {
            "architecture": "recurrent_low_rank_10m",
            "target_parameters": TARGET_PARAMETERS,
            "trainable_parameters": self.count_parameters(),
            "tied_input_output_embedding": True,
            "parameters": [
                {"name": name, "shape": list(parameter.shape), "numel": parameter.numel()}
                for name, parameter in self.named_parameters()
            ],
        }

    def forward(self, input_ids: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be torch.long with shape [batch, sequence]")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= VOCAB_SIZE):
            raise ValueError("byte IDs must be in [0, 255]")
        batch = input_ids.shape[0]
        if state is None:
            state = self.embedding.weight.new_zeros((batch, RECURRENT10M_WIDTH))
        elif state.shape != (batch, RECURRENT10M_WIDTH):
            raise ValueError(f"state must have shape {(batch, RECURRENT10M_WIDTH)}")
        outputs = []
        for token_ids in input_ids.unbind(dim=1):
            embedded = self.embedding(token_ids)
            low_rank = state @ self.recurrent_down.t()
            state = torch.tanh(embedded + state + low_rank @ self.recurrent_up.t())
            outputs.append(state @ self.embedding.weight.t())
        if not outputs:
            return self.embedding.weight.new_empty((batch, 0, VOCAB_SIZE)), state
        return torch.stack(outputs, dim=1), state


class EpisodicMemory10M(nn.Module):
    """Full-rank recurrent core with learned query/key episodic retrieval."""

    def __init__(self, memory_capacity: int = MEMORY10M_CAPACITY) -> None:
        super().__init__()
        if memory_capacity < 1:
            raise ValueError("memory_capacity must be positive")
        self.memory_capacity = memory_capacity
        self.embedding = nn.Embedding(VOCAB_SIZE, MEMORY10M_WIDTH)
        self.recurrent = nn.Parameter(torch.empty(MEMORY10M_WIDTH, MEMORY10M_WIDTH))
        self.query = nn.Parameter(torch.empty(MEMORY10M_KEY_DIM, MEMORY10M_WIDTH))
        self.key = nn.Parameter(torch.empty(MEMORY10M_KEY_DIM, MEMORY10M_WIDTH))
        self.reset_parameters()
        self._assert_budget()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.recurrent)
        nn.init.xavier_uniform_(self.query)
        nn.init.xavier_uniform_(self.key)

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _assert_budget(self) -> None:
        actual = self.count_parameters()
        if actual != TARGET_PARAMETERS:
            raise RuntimeError(f"EpisodicMemory10M has {actual:,} parameters, expected {TARGET_PARAMETERS:,}")

    def parameter_manifest(self) -> dict[str, Any]:
        return {
            "architecture": "full_rank_recurrent_episodic_memory_10m",
            "target_parameters": TARGET_PARAMETERS,
            "trainable_parameters": self.count_parameters(),
            "tied_input_output_embedding": True,
            "runtime_memory_capacity": self.memory_capacity,
            "runtime_memory_is_trainable_parameter": False,
            "parameters": [
                {"name": name, "shape": list(parameter.shape), "numel": parameter.numel()}
                for name, parameter in self.named_parameters()
            ],
        }

    def _read(self, state: Tensor, memory: Tensor) -> Tensor:
        if memory.shape[1] == 0:
            return torch.zeros_like(state)
        query = state @ self.query.t()
        keys = memory @ self.key.t()
        scores = torch.einsum("bd,bmd->bm", query, keys) / math.sqrt(MEMORY10M_KEY_DIM)
        weights = torch.softmax(scores, dim=-1)
        return torch.einsum("bm,bmh->bh", weights, memory)

    def forward(
        self,
        input_ids: Tensor,
        state: Tensor | None = None,
        memory: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be torch.long with shape [batch, sequence]")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= VOCAB_SIZE):
            raise ValueError("byte IDs must be in [0, 255]")
        batch = input_ids.shape[0]
        if state is None:
            state = self.embedding.weight.new_zeros((batch, MEMORY10M_WIDTH))
        elif state.shape != (batch, MEMORY10M_WIDTH):
            raise ValueError(f"state must have shape {(batch, MEMORY10M_WIDTH)}")
        if memory is None:
            memory = self.embedding.weight.new_empty((batch, 0, MEMORY10M_WIDTH))
        elif (
            memory.ndim != 3
            or memory.shape[0] != batch
            or memory.shape[2] != MEMORY10M_WIDTH
            or memory.shape[1] > self.memory_capacity
        ):
            raise ValueError("memory must have shape [batch, <=capacity, 2500]")
        outputs = []
        for token_ids in input_ids.unbind(dim=1):
            retrieved = self._read(state, memory)
            embedded = self.embedding(token_ids)
            state = torch.tanh(embedded + state + state @ self.recurrent.t() + retrieved)
            outputs.append(state @ self.embedding.weight.t())
            memory = torch.cat((memory, state.unsqueeze(1)), dim=1)
            if memory.shape[1] > self.memory_capacity:
                memory = memory[:, -self.memory_capacity :, :]
        if not outputs:
            logits = self.embedding.weight.new_empty((batch, 0, VOCAB_SIZE))
            return logits, state, memory
        return torch.stack(outputs, dim=1), state, memory


TRANSFORMER10M_WIDTH = 711
TRANSFORMER10M_HEADS = 3
TRANSFORMER10M_FFN = 5_473
TRANSFORMER10M_HEAD_DIM = TRANSFORMER10M_WIDTH // TRANSFORMER10M_HEADS
TRANSFORMER10M_ROTARY_DIM = TRANSFORMER10M_HEAD_DIM - TRANSFORMER10M_HEAD_DIM % 2


class _RMSScaleNorm(nn.Module):
    """RMS normalization with a learned scale and no bias."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return x * scale.to(x.dtype) * self.weight


class _AffineRMSNorm(nn.Module):
    """RMS normalization with learned scale and bias."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return x * scale.to(x.dtype) * self.weight + self.bias


class Transformer10M(nn.Module):
    """Exact-budget causal Transformer decoder with tied byte input/output weights.

    This is a one-block reference architecture. Its wide feed-forward layer is
    selected by an explicit integer parameter budget, not claimed as an optimal
    Transformer shape. Rotary positions are applied without adding parameters.
    """

    def __init__(self) -> None:
        super().__init__()
        width = TRANSFORMER10M_WIDTH
        self.embedding = nn.Embedding(VOCAB_SIZE, width)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.input_norm = _RMSScaleNorm(width)
        self.output_norm = _RMSScaleNorm(width)
        self.attention_norm = _AffineRMSNorm(width)
        self.feed_forward_norm = _AffineRMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=True)
        self.attention_output = nn.Linear(width, width, bias=True)
        self.feed_forward_up = nn.Linear(width, TRANSFORMER10M_FFN, bias=True)
        self.feed_forward_down = nn.Linear(TRANSFORMER10M_FFN, width, bias=True)
        self._assert_budget()

    def count_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def _assert_budget(self) -> None:
        actual = self.count_parameters()
        if actual != TARGET_PARAMETERS:
            raise RuntimeError(
                f"Transformer10M has {actual:,} parameters, expected {TARGET_PARAMETERS:,}"
            )

    def parameter_manifest(self) -> dict[str, Any]:
        return {
            "architecture": "causal_transformer_10m",
            "target_parameters": TARGET_PARAMETERS,
            "trainable_parameters": self.count_parameters(),
            "tied_input_output_embedding": True,
            "width": TRANSFORMER10M_WIDTH,
            "heads": TRANSFORMER10M_HEADS,
            "head_dim": TRANSFORMER10M_HEAD_DIM,
            "rotary_dim": TRANSFORMER10M_ROTARY_DIM,
            "feed_forward_dim": TRANSFORMER10M_FFN,
            "layers": 1,
            "causal_attention": True,
            "parameters": [
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "numel": parameter.numel(),
                }
                for name, parameter in self.named_parameters()
            ],
        }

    @staticmethod
    def _apply_rope(x: Tensor) -> Tensor:
        rotary_dim = TRANSFORMER10M_ROTARY_DIM
        if rotary_dim == 0 or x.shape[-2] == 0:
            return x
        length = x.shape[-2]
        inv_freq = torch.exp(
            torch.arange(
                0,
                rotary_dim,
                2,
                device=x.device,
                dtype=torch.float32,
            )
            * (-math.log(10_000.0) / rotary_dim)
        )
        positions = torch.arange(length, device=x.device, dtype=torch.float32)
        angles = positions[:, None] * inv_freq[None, :]
        cos = angles.cos().to(x.dtype)[None, None, :, :]
        sin = angles.sin().to(x.dtype)[None, None, :, :]
        paired = x[..., :rotary_dim].reshape(
            *x.shape[:-1], rotary_dim // 2, 2
        )
        even, odd = paired[..., 0], paired[..., 1]
        rotated = torch.stack(
            (even * cos - odd * sin, even * sin + odd * cos),
            dim=-1,
        ).flatten(-2)
        if rotary_dim == x.shape[-1]:
            return rotated
        return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be torch.long with shape [batch, sequence]")
        if input_ids.numel() and (
            input_ids.min() < 0 or input_ids.max() >= VOCAB_SIZE
        ):
            raise ValueError("byte IDs must be in [0, 255]")

        batch, length = input_ids.shape
        if length == 0:
            return self.embedding.weight.new_empty((batch, 0, VOCAB_SIZE))

        # Preserve the small tied-embedding scale on the residual stream.
        # The attention/FFN pre-norms normalize only their sublayer inputs.
        hidden = self.input_norm(self.embedding(input_ids)) * 0.02
        qkv = self.qkv(self.attention_norm(hidden))
        qkv = qkv.view(
            batch,
            length,
            3,
            TRANSFORMER10M_HEADS,
            TRANSFORMER10M_HEAD_DIM,
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)
        query, key = self._apply_rope(query), self._apply_rope(key)

        scores = (
            query @ key.transpose(-2, -1)
        ) * (TRANSFORMER10M_HEAD_DIM ** -0.5)
        future = torch.triu(
            torch.ones((length, length), device=input_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(future, torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1) @ value
        attention = attention.transpose(1, 2).contiguous().view(
            batch, length, TRANSFORMER10M_WIDTH
        )
        hidden = hidden + self.attention_output(attention)
        feed_forward = self.feed_forward_up(self.feed_forward_norm(hidden))
        hidden = hidden + self.feed_forward_down(torch.nn.functional.silu(feed_forward))
        normalized = self.output_norm(hidden)
        return normalized @ self.embedding.weight.transpose(0, 1)
