"""Capacity-scaled dense recurrent byte model for UAGI-022.

This prototype preserves the baseline's tied byte embedding and low-rank
recurrent factors while making width, rank, and recurrent depth explicit.
It is a research scaling control, not a claim of improved capability.
"""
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
    """Stacked low-rank recurrent transformations with a tied byte table.

    For each byte, its embedding is added to the recurrent state. The state
    then passes through a fixed number of residual low-rank transformations.
    The same embedding table is used for input lookup and output projection.

    Trainable parameter equation:
        P = vocab_size * hidden_size
            + recurrent_layers * 2 * hidden_size * recurrent_rank
    """

    def __init__(
        self,
        hidden_size: int = M_HIDDEN_SIZE,
        recurrent_rank: int = M_RECURRENT_RANK,
        recurrent_layers: int = M_RECURRENT_LAYERS,
        expected_parameter_budget: int | None = M_PARAMETER_BUDGET,
    ) -> None:
        super().__init__()
        if hidden_size < 1 or recurrent_rank < 1 or recurrent_layers < 1:
            raise ValueError("hidden_size, recurrent_rank, and recurrent_layers must be positive")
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
        self.reset_parameters()

        actual = self.count_parameters()
        if expected_parameter_budget is not None and actual != expected_parameter_budget:
            raise RuntimeError(
                f"Scaled model parameter budget mismatch: {actual} != "
                f"{expected_parameter_budget}"
            )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        for down, up in zip(self.recurrent_down, self.recurrent_up, strict=True):
            nn.init.xavier_uniform_(down)
            nn.init.xavier_uniform_(up)

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def parameter_manifest(self) -> dict[str, Any]:
        rows = [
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
            "trainable_scalars": self.count_parameters(),
            "parameters": rows,
            "vocab_size": VOCAB_SIZE,
            "hidden_size": self.hidden_size,
            "recurrent_rank": self.recurrent_rank,
            "recurrent_layers": self.recurrent_layers,
            "tied_input_output_embedding": True,
            "external_pretrained_components": False,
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
            state = self.embedding.weight.new_zeros((batch_size, self.hidden_size))
        elif state.shape != (batch_size, self.hidden_size):
            raise ValueError(f"state must have shape {(batch_size, self.hidden_size)}")

        outputs: list[Tensor] = []
        for token_ids in input_ids.unbind(dim=1):
            state = state + self.embedding(token_ids)
            for down, up in zip(self.recurrent_down, self.recurrent_up, strict=True):
                delta = (state @ down.t()) @ up.t()
                state = torch.tanh(state + delta)
            outputs.append(state @ self.embedding.weight.t())

        if not outputs:
            empty = self.embedding.weight.new_empty((batch_size, 0, VOCAB_SIZE))
            return empty, state
        return torch.stack(outputs, dim=1), state

    @staticmethod
    def encode(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(byte_ids: list[int]) -> str:
        return bytes(byte_ids).decode("utf-8", errors="replace")


def build_m_scale_model() -> ScaledRecurrentModel:
    """Instantiate the exact 1,296,000-parameter dense M-tier prototype."""
    return ScaledRecurrentModel()
