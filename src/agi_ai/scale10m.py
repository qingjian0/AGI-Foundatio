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
