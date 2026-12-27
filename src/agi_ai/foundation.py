"""Exact-budget byte-level recurrent Foundation candidate.

This is a falsifiable research baseline, not a claim of AGI.
The only trainable tensors are a tied byte embedding/output table and
low-rank recurrent factors. No biases or hidden trainable state are used.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

VOCAB_SIZE = 256
HIDDEN_SIZE = 360
RECURRENT_RANK = 52
PARAMETER_BUDGET = 129_600


class FoundationModel(nn.Module):
    """A 360-state byte model with a rank-52 recurrent update and fixed gain.

    For row-vector state h and byte b:
        h' = tanh(E[b] + g * (h + (h B^T) A^T))
        logits = h' E^T

    E is shared between input lookup and output projection. A and B are
    the only other trainable tensors. The initial state is fixed zero.
    """

    def __init__(self, recurrent_gain: float = 1.0) -> None:
        super().__init__()
        if not math.isfinite(recurrent_gain) or not 0.0 <= recurrent_gain <= 1.0:
            raise ValueError("recurrent_gain must be finite and in [0, 1]")
        self.recurrent_gain = float(recurrent_gain)
        self.embedding = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
        self.recurrent_down = nn.Parameter(torch.empty(RECURRENT_RANK, HIDDEN_SIZE))
        self.recurrent_up = nn.Parameter(torch.empty(HIDDEN_SIZE, RECURRENT_RANK))
        self.reset_parameters()
        if self.count_parameters() != PARAMETER_BUDGET:
            raise RuntimeError(
                f"Foundation parameter budget mismatch: {self.count_parameters()} "
                f"!= {PARAMETER_BUDGET}"
            )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.recurrent_down)
        nn.init.xavier_uniform_(self.recurrent_up)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_manifest(self) -> dict[str, Any]:
        rows = []
        for name, parameter in self.named_parameters():
            rows.append(
                {
                    "id": name,
                    "shape": list(parameter.shape),
                    "numel": parameter.numel(),
                    "trainable": parameter.requires_grad,
                }
            )
        return {
            "budget": PARAMETER_BUDGET,
            "trainable_scalars": self.count_parameters(),
            "parameters": rows,
            "tied_input_output_embedding": True,
            "external_pretrained_components": False,
            "recurrent_gain": self.recurrent_gain,
        }

    def forward(self, input_ids: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Process byte IDs [batch, sequence], returning logits and final state."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long byte IDs")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= VOCAB_SIZE):
            raise ValueError("byte IDs must be in [0, 255]")

        batch_size = input_ids.shape[0]
        if state is None:
            state = self.embedding.weight.new_zeros((batch_size, HIDDEN_SIZE))
        elif state.shape != (batch_size, HIDDEN_SIZE):
            raise ValueError(f"state must have shape {(batch_size, HIDDEN_SIZE)}")

        outputs: list[Tensor] = []
        for token_ids in input_ids.unbind(dim=1):
            token_embedding = self.embedding(token_ids)
            low_rank_state = state @ self.recurrent_down.t()
            recurrent_delta = low_rank_state @ self.recurrent_up.t()
            if self.recurrent_gain == 1.0:
                # Preserve the historical baseline operation order exactly.
                state = torch.tanh(token_embedding + state + recurrent_delta)
            else:
                state = torch.tanh(
                    token_embedding
                    + self.recurrent_gain * state
                    + self.recurrent_gain * recurrent_delta
                )
            outputs.append(state @ self.embedding.weight.t())

        if not outputs:
            empty = self.embedding.weight.new_empty((batch_size, 0, VOCAB_SIZE))
            return empty, state
        return torch.stack(outputs, dim=1), state

    @staticmethod
    def encode(text: str) -> list[int]:
        """Encode Unicode text as UTF-8 bytes; no learned tokenizer is used."""
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(byte_ids: list[int]) -> str:
        """Decode UTF-8 bytes, replacing malformed sequences explicitly."""
        return bytes(byte_ids).decode("utf-8", errors="replace")
