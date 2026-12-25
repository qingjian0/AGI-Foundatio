"""Sparse top-k expert recurrent byte model for UAGI-023.

The model is an exact 1,296,000-parameter sparse-compute counterpart to the
UAGI-022 dense M-tier control. Total parameters and per-token active parameters
are reported separately. Routing is token-local and only selected experts are
evaluated for each batch subset.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

VOCAB_SIZE = 256
HIDDEN_SIZE = 360
SHARED_RANK = 52
EXPERT_COUNT = 8
EXPERT_RANK = 202
DEFAULT_TOP_K = 2
PARAMETER_BUDGET = 1_296_000


class LowRankExpert(nn.Module):
    """Bias-free low-rank residual transform."""

    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Parameter(torch.empty(rank, hidden_size))
        self.up = nn.Parameter(torch.empty(hidden_size, rank))
        nn.init.xavier_uniform_(self.down)
        nn.init.xavier_uniform_(self.up)

    def forward(self, state: Tensor) -> Tensor:
        return (state @ self.down.t()) @ self.up.t()


class SparseExpertFoundation(nn.Module):
    """Exact-budget recurrent byte model with sparse top-k expert execution.

    Parameter equation:
        P = 256H + 2H*R_shared + H*N + N*(2H*R_expert)

    Default arithmetic:
        92,160 + 37,440 + 2,880 + 1,163,520 = 1,296,000.

    Per-token active parameter accounting includes the tied byte table,
    shared recurrent factors, router matrix, and only top_k expert pairs.
    """

    def __init__(
        self,
        hidden_size: int = HIDDEN_SIZE,
        shared_rank: int = SHARED_RANK,
        expert_count: int = EXPERT_COUNT,
        expert_rank: int = EXPERT_RANK,
        top_k: int = DEFAULT_TOP_K,
        expected_parameter_budget: int | None = PARAMETER_BUDGET,
    ) -> None:
        super().__init__()
        if min(hidden_size, shared_rank, expert_count, expert_rank) < 1:
            raise ValueError("all dimensions must be positive")
        if not 1 <= top_k <= expert_count:
            raise ValueError("top_k must be between 1 and expert_count")

        self.hidden_size = hidden_size
        self.shared_rank = shared_rank
        self.expert_count = expert_count
        self.expert_rank = expert_rank
        self.top_k = top_k
        self.expected_parameter_budget = expected_parameter_budget

        self.embedding = nn.Embedding(VOCAB_SIZE, hidden_size)
        self.shared_down = nn.Parameter(torch.empty(shared_rank, hidden_size))
        self.shared_up = nn.Parameter(torch.empty(hidden_size, shared_rank))
        self.router = nn.Parameter(torch.empty(hidden_size, expert_count))
        self.experts = nn.ModuleList(
            [LowRankExpert(hidden_size, expert_rank) for _ in range(expert_count)]
        )
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.shared_down)
        nn.init.xavier_uniform_(self.shared_up)
        nn.init.xavier_uniform_(self.router)

        actual = self.count_parameters()
        if expected_parameter_budget is not None and actual != expected_parameter_budget:
            raise RuntimeError(
                f"Sparse expert parameter budget mismatch: {actual} != "
                f"{expected_parameter_budget}"
            )

    def count_parameters(self) -> int:
        """Count unique instantiated trainable scalars."""
        seen: set[int] = set()
        total = 0
        for parameter in self.parameters():
            if parameter.requires_grad and id(parameter) not in seen:
                seen.add(id(parameter))
                total += parameter.numel()
        return total

    def active_parameter_count(self, top_k: int | None = None) -> int:
        """Count trainable scalars used for one token at the requested k."""
        k = self.top_k if top_k is None else top_k
        if not 1 <= k <= self.expert_count:
            raise ValueError("top_k must be between 1 and expert_count")
        shared = (
            VOCAB_SIZE * self.hidden_size
            + 2 * self.hidden_size * self.shared_rank
            + self.hidden_size * self.expert_count
        )
        per_expert = 2 * self.hidden_size * self.expert_rank
        return shared + k * per_expert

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
            "budget": self.expected_parameter_budget,
            "total_trainable_scalars": self.count_parameters(),
            "active_trainable_scalars_per_token": self.active_parameter_count(),
            "parameters": parameters,
            "vocab_size": VOCAB_SIZE,
            "hidden_size": self.hidden_size,
            "shared_rank": self.shared_rank,
            "expert_count": self.expert_count,
            "expert_rank": self.expert_rank,
            "top_k": self.top_k,
            "tied_input_output_embedding": True,
            "external_pretrained_components": False,
        }

    def forward(
        self,
        input_ids: Tensor,
        state: Tensor | None = None,
        return_routing: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        """Process [batch, sequence] byte IDs; optionally return expert counts."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long byte IDs")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= VOCAB_SIZE):
            raise ValueError("byte IDs must be in [0, 255]")

        batch_size = input_ids.shape[0]
        expected_state_shape = (batch_size, self.hidden_size)
        if state is None:
            state = self.embedding.weight.new_zeros(expected_state_shape)
        elif state.shape != expected_state_shape:
            raise ValueError(f"state must have shape {expected_state_shape}")

        outputs: list[Tensor] = []
        routing_counts = torch.zeros(
            self.expert_count, dtype=torch.long, device=input_ids.device
        )

        for token_ids in input_ids.unbind(dim=1):
            state = state + self.embedding(token_ids)
            shared_delta = (state @ self.shared_down.t()) @ self.shared_up.t()
            router_logits = state @ self.router
            top_values, top_indices = torch.topk(router_logits, self.top_k, dim=-1)
            top_weights = torch.softmax(top_values, dim=-1)
            routing_counts = routing_counts + torch.bincount(
                top_indices.reshape(-1), minlength=self.expert_count
            )

            expert_delta = torch.zeros_like(state)
            for expert_id, expert in enumerate(self.experts):
                selected = top_indices.eq(expert_id)
                row_indices = selected.any(dim=-1).nonzero(as_tuple=False).flatten()
                if row_indices.numel() == 0:
                    continue
                slots = selected[row_indices].to(torch.int64).argmax(dim=-1)
                weights = top_weights[row_indices, slots].unsqueeze(-1)
                selected_delta = expert(state.index_select(0, row_indices))
                expert_delta = expert_delta.index_add(
                    0, row_indices, selected_delta * weights
                )

            state = torch.tanh(state + shared_delta + expert_delta)
            outputs.append(state @ self.embedding.weight.t())

        if outputs:
            logits = torch.stack(outputs, dim=1)
        else:
            logits = self.embedding.weight.new_empty((batch_size, 0, VOCAB_SIZE))

        if return_routing:
            return logits, state, routing_counts
        return logits, state


def build_sparse_expert_model() -> SparseExpertFoundation:
    """Build the exact 1,296,000-parameter, top-2 sparse expert prototype."""
    return SparseExpertFoundation()
