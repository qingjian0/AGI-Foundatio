"""Capacity-matched dense recurrent control for UAGI-024."""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

VOCAB_SIZE = 256
M_HIDDEN_SIZE = 720
M_RECURRENT_RANK = 193
M_RECURRENT_LAYERS = 4
M_PARAMETER_BUDGET = 1_296_000


class ScaledRecurrentModel(nn.Module):
    """Dense M-tier control with tied byte embeddings and stacked low-rank layers."""

    def __init__(
        self,
        hidden_size: int = M_HIDDEN_SIZE,
        recurrent_rank: int = M_RECURRENT_RANK,
        recurrent_layers: int = M_RECURRENT_LAYERS,
        expected_parameter_budget: int | None = M_PARAMETER_BUDGET,
    ) -> None:
        super().__init__()
        if min(hidden_size, recurrent_rank, recurrent_layers) < 1:
            raise ValueError("all dimensions must be positive")
        self.hidden_size = hidden_size
        self.recurrent_rank = recurrent_rank
        self.recurrent_layers = recurrent_layers
        self.expected_parameter_budget = expected_parameter_budget
        self.embedding = nn.Embedding(VOCAB_SIZE, hidden_size)
        self.recurrent_down = nn.ParameterList(
            [nn.Parameter(torch.empty(recurrent_rank, hidden_size)) for _ in range(recurrent_layers)]
        )
        self.recurrent_up = nn.ParameterList(
            [nn.Parameter(torch.empty(hidden_size, recurrent_rank)) for _ in range(recurrent_layers)]
        )
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        for down, up in zip(self.recurrent_down, self.recurrent_up, strict=True):
            nn.init.xavier_uniform_(down)
            nn.init.xavier_uniform_(up)
        actual = self.count_parameters()
        if expected_parameter_budget is not None and actual != expected_parameter_budget:
            raise RuntimeError(f"dense parameter budget mismatch: {actual} != {expected_parameter_budget}")

    def count_parameters(self) -> int:
        seen: set[int] = set()
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in seen and not seen.add(id(parameter))
        )

    def parameter_manifest(self) -> dict[str, Any]:
        return {
            "total_trainable_scalars": self.count_parameters(),
            "hidden_size": self.hidden_size,
            "recurrent_rank": self.recurrent_rank,
            "recurrent_layers": self.recurrent_layers,
        }

    def forward(self, input_ids: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a rank-2 torch.long tensor")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= VOCAB_SIZE):
            raise ValueError("byte IDs must be in [0, 255]")
        batch_size = input_ids.shape[0]
        if state is None:
            state = self.embedding.weight.new_zeros((batch_size, self.hidden_size))
        elif state.shape != (batch_size, self.hidden_size):
            raise ValueError(f"state must have shape {(batch_size, self.hidden_size)}")
        outputs: list[Tensor] = []
        for token_ids in input_ids.unbind(dim=1):
            state = state + self.embedding(token_ids)
            for down, up in zip(self.recurrent_down, self.recurrent_up, strict=True):
                state = torch.tanh(state + (state @ down.t()) @ up.t())
            outputs.append(state @ self.embedding.weight.t())
        if not outputs:
            return self.embedding.weight.new_empty((batch_size, 0, VOCAB_SIZE)), state
        return torch.stack(outputs, dim=1), state
