"""Parameter-matched recurrent control for copy/lookup diagnostics."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class ByteGRUControl(nn.Module):
    """A standard one-layer byte GRU with approximately 129.6k parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(256, 88)
        self.recurrent = nn.GRU(input_size=88, hidden_size=120, batch_first=True)
        self.output = nn.Linear(120, 256)

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def forward(
        self, input_ids: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a rank-2 torch.long tensor")
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() > 255):
            raise ValueError("byte IDs must be in [0, 255]")
        embedded = self.embedding(input_ids)
        hidden, final_state = self.recurrent(embedded, state)
        return self.output(hidden), final_state
