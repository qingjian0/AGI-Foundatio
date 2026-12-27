"""Exact-budget recurrent candidate with non-parametric episodic memory.

The memory stores prior hidden states. Learned query/key projections perform
content-addressed retrieval; memory capacity and FIFO policy are fixed runtime
configuration, not learned parameters.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

MEMORY_VOCAB_SIZE = 256
MEMORY_HIDDEN_SIZE = 240
MEMORY_KEY_SIZE = 22
MEMORY_CAPACITY = 128
MEMORY_PARAMETER_BUDGET = 129_600


class FoundationMemoryModel(nn.Module):
    """Byte-level recurrent model with a bounded associative state memory.

    Trainable tensors:
      E: [256, 240] tied byte input/output embedding
      W: [240, 240] full-rank recurrent transition
      Q: [22, 240] query projection
      K: [22, 240] memory-key projection

    At each step, prior hidden states are read by scaled dot-product
    content addressing. The new hidden state is appended to a FIFO memory.
    """

    def __init__(
        self,
        memory_capacity: int = MEMORY_CAPACITY,
        recurrent_gain: float = 1.0,
        memory_read_mode: str = "learned",
    ) -> None:
        super().__init__()
        if not math.isfinite(recurrent_gain) or not 0.0 <= recurrent_gain <= 1.0:
            raise ValueError("recurrent_gain must be finite and in [0, 1]")
        if memory_capacity < 1:
            raise ValueError("memory_capacity must be positive")
        if memory_read_mode not in {"learned", "disabled", "shuffled_values"}:
            raise ValueError("memory_read_mode must be learned, disabled, or shuffled_values")
        self.memory_read_mode = memory_read_mode
        self.memory_capacity = memory_capacity
        self.recurrent_gain = float(recurrent_gain)
        self.embedding = nn.Embedding(MEMORY_VOCAB_SIZE, MEMORY_HIDDEN_SIZE)
        self.recurrent = nn.Parameter(torch.empty(MEMORY_HIDDEN_SIZE, MEMORY_HIDDEN_SIZE))
        self.query = nn.Parameter(torch.empty(MEMORY_KEY_SIZE, MEMORY_HIDDEN_SIZE))
        self.key = nn.Parameter(torch.empty(MEMORY_KEY_SIZE, MEMORY_HIDDEN_SIZE))
        self.reset_parameters()
        if self.count_parameters() != MEMORY_PARAMETER_BUDGET:
            raise RuntimeError(
                f"Memory candidate budget mismatch: {self.count_parameters()} "
                f"!= {MEMORY_PARAMETER_BUDGET}"
            )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.recurrent)
        nn.init.xavier_uniform_(self.query)
        nn.init.xavier_uniform_(self.key)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_manifest(self) -> dict[str, Any]:
        parameters = [
            {
                "id": name,
                "shape": list(parameter.shape),
                "numel": parameter.numel(),
                "trainable": parameter.requires_grad,
            }
            for name, parameter in self.named_parameters()
        ]
        return {
            "budget": MEMORY_PARAMETER_BUDGET,
            "trainable_scalars": self.count_parameters(),
            "parameters": parameters,
            "tied_input_output_embedding": True,
            "external_pretrained_components": False,
            "memory_capacity": self.memory_capacity,
            "memory_read_mode": self.memory_read_mode,
            "recurrent_gain": self.recurrent_gain,
        }

    def _read_memory(self, state: Tensor, memory: Tensor) -> Tensor:
        if memory.shape[1] == 0 or self.memory_read_mode == "disabled":
            return torch.zeros_like(state)
        query = state @ self.query.t()
        keys = memory @ self.key.t()
        scores = torch.einsum("bd,bmd->bm", query, keys) / math.sqrt(MEMORY_KEY_SIZE)
        weights = torch.softmax(scores, dim=-1)
        values = memory
        if self.memory_read_mode == "shuffled_values" and memory.shape[1] > 1:
            values = memory.roll(shifts=1, dims=1)
        return torch.einsum("bm,bmh->bh", weights, values)

    def forward(
        self,
        input_ids: Tensor,
        state: Tensor | None = None,
        memory: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Process byte IDs [batch, sequence]; return logits, state, memory."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long byte IDs")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= MEMORY_VOCAB_SIZE):
            raise ValueError("byte IDs must be in [0, 255]")

        batch_size = input_ids.shape[0]
        if state is None:
            state = self.embedding.weight.new_zeros((batch_size, MEMORY_HIDDEN_SIZE))
        elif state.shape != (batch_size, MEMORY_HIDDEN_SIZE):
            raise ValueError(f"state must have shape {(batch_size, MEMORY_HIDDEN_SIZE)}")
        if memory is None:
            memory = self.embedding.weight.new_empty((batch_size, 0, MEMORY_HIDDEN_SIZE))
        elif (
            memory.ndim != 3
            or memory.shape[0] != batch_size
            or memory.shape[2] != MEMORY_HIDDEN_SIZE
            or memory.shape[1] > self.memory_capacity
        ):
            raise ValueError("memory must have shape [batch, <=capacity, 240]")

        outputs: list[Tensor] = []
        for token_ids in input_ids.unbind(dim=1):
            retrieved = self._read_memory(state, memory)
            token_embedding = self.embedding(token_ids)
            recurrent_delta = state @ self.recurrent.t()
            if self.recurrent_gain == 1.0:
                # Preserve the historical baseline operation order exactly.
                state = torch.tanh(token_embedding + state + recurrent_delta + retrieved)
            else:
                state = torch.tanh(
                    token_embedding
                    + self.recurrent_gain * state
                    + self.recurrent_gain * recurrent_delta
                    + self.recurrent_gain * retrieved
                )
            outputs.append(state @ self.embedding.weight.t())
            memory = torch.cat((memory, state.unsqueeze(1)), dim=1)
            if memory.shape[1] > self.memory_capacity:
                memory = memory[:, -self.memory_capacity :, :]

        if not outputs:
            empty = self.embedding.weight.new_empty((batch_size, 0, MEMORY_VOCAB_SIZE))
            return empty, state, memory
        return torch.stack(outputs, dim=1), state, memory

    @staticmethod
    def encode(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(byte_ids: list[int]) -> str:
        return bytes(byte_ids).decode("utf-8", errors="replace")
