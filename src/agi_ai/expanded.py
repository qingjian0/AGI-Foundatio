"""A-derived sparse expansion model with an exact 129.6M parameter budget.

The original 129,600-parameter A Core remains an explicit submodule.
Ten state-conditioned experts add exactly 129,470,400 trainable scalars.
Top-1 straight-through routing activates one expert per token. Zero-initialized
expert output projections make the initial function exactly match A Core.
This is an auditable scale-up hypothesis, not a claim of improved capability.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from agi_ai.foundation import HIDDEN_SIZE, PARAMETER_BUDGET, FoundationModel

EXPANDED_PARAMETER_BUDGET = 129_600_000
EXPANSION_PARAMETER_BUDGET = EXPANDED_PARAMETER_BUDGET - PARAMETER_BUDGET
EXPERT_COUNT = 10
ROUTER_PARAMETER_COUNT = EXPERT_COUNT * HIDDEN_SIZE
EXPERT_WIDTHS = (17_982,) * 9 + (17_977,)
EXPERT_PARAMETER_BUDGET = sum(2 * HIDDEN_SIZE * width for width in EXPERT_WIDTHS)

if EXPERT_PARAMETER_BUDGET + ROUTER_PARAMETER_COUNT != EXPANSION_PARAMETER_BUDGET:
    raise RuntimeError("A-Expanded component budget arithmetic is inconsistent")


class ExpansionExpert(nn.Module):
    """Bias-free GELU bottleneck expert mapping 360 -> width -> 360."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.down = nn.Parameter(torch.empty(width, HIDDEN_SIZE))
        self.up = nn.Parameter(torch.empty(HIDDEN_SIZE, width))
        nn.init.xavier_uniform_(self.down)
        # Preserve the A Core function at initialization.
        nn.init.zeros_(self.up)

    def forward(self, state: Tensor) -> Tensor:
        hidden = F.gelu(state @ self.down.t())
        return (hidden @ self.up.t()) / math.sqrt(self.down.shape[0])


class AExpandedModel(nn.Module):
    """A Core plus a sparse, state-routed 129,470,400-parameter expansion.

    For each byte step, the A Core forms its original pre-activation. A
    learned router selects one of ten experts; a straight-through gate gives
    the router a gradient while only the selected expert is evaluated.
    The selected residual is added before the original tanh transition.
    """

    def __init__(self, recurrent_gain: float = 1.0) -> None:
        super().__init__()
        self.core = FoundationModel(recurrent_gain=recurrent_gain)
        self.router = nn.Parameter(torch.empty(EXPERT_COUNT, HIDDEN_SIZE))
        nn.init.normal_(self.router, mean=0.0, std=0.02)
        self.experts = nn.ModuleList(ExpansionExpert(width) for width in EXPERT_WIDTHS)
        if self.count_parameters() != EXPANDED_PARAMETER_BUDGET:
            raise RuntimeError(
                f"A-Expanded budget mismatch: {self.count_parameters()} "
                f"!= {EXPANDED_PARAMETER_BUDGET}"
            )

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def parameter_manifest(self) -> dict[str, Any]:
        expert_rows = [
            {
                "expert": index,
                "width": width,
                "parameters": 2 * HIDDEN_SIZE * width,
                "active_per_token": True,
            }
            for index, width in enumerate(EXPERT_WIDTHS)
        ]
        return {
            "budget": EXPANDED_PARAMETER_BUDGET,
            "trainable_scalars": self.count_parameters(),
            "core_parameters": self.core.count_parameters(),
            "router_parameters": self.router.numel(),
            "expert_parameters": EXPERT_PARAMETER_BUDGET,
            "expert_count": EXPERT_COUNT,
            "expert_widths": list(EXPERT_WIDTHS),
            "experts": expert_rows,
            "routing": "state-conditioned top-1 with straight-through softmax gate",
            "active_expert_parameters_per_token": [
                2 * HIDDEN_SIZE * width for width in EXPERT_WIDTHS
            ],
            "core_function_preserved_at_initialization": True,
            "external_pretrained_components": False,
        }

    def _route_expansion(self, state: Tensor) -> Tensor:
        probabilities = torch.softmax(state @ self.router.t(), dim=-1)
        selected = probabilities.argmax(dim=-1)
        delta = torch.zeros_like(state)
        for expert_index, expert in enumerate(self.experts):
            rows = torch.nonzero(selected == expert_index, as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            expert_input = state.index_select(0, rows)
            expert_delta = expert(expert_input)
            selected_probability = probabilities.index_select(0, rows)[:, expert_index]
            straight_through_gate = 1.0 + selected_probability - selected_probability.detach()
            delta = delta.index_copy(
                0, rows, expert_delta * straight_through_gate.unsqueeze(-1)
            )
        return delta

    def forward(
        self, input_ids: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long byte IDs")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= 256):
            raise ValueError("byte IDs must be in [0, 255]")

        batch_size = input_ids.shape[0]
        if state is None:
            state = self.core.embedding.weight.new_zeros((batch_size, HIDDEN_SIZE))
        elif state.shape != (batch_size, HIDDEN_SIZE):
            raise ValueError(f"state must have shape {(batch_size, HIDDEN_SIZE)}")

        outputs: list[Tensor] = []
        for token_ids in input_ids.unbind(dim=1):
            token_embedding = self.core.embedding(token_ids)
            low_rank_state = state @ self.core.recurrent_down.t()
            recurrent_delta = low_rank_state @ self.core.recurrent_up.t()
            if self.core.recurrent_gain == 1.0:
                # Preserve the exact historical A Core arithmetic order.
                preactivation = token_embedding + state + recurrent_delta
            else:
                gain = self.core.recurrent_gain
                preactivation = token_embedding + gain * state + gain * recurrent_delta
            expansion_delta = self._route_expansion(preactivation)
            state = torch.tanh(preactivation + expansion_delta)
            outputs.append(state @ self.core.embedding.weight.t())

        if not outputs:
            empty = self.core.embedding.weight.new_empty((batch_size, 0, 256))
            return empty, state
        return torch.stack(outputs, dim=1), state

    @staticmethod
    def encode(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(byte_ids: list[int]) -> str:
        return bytes(byte_ids).decode("utf-8", errors="replace")
