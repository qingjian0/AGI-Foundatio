"""Parameter-matched recurrent and feed-forward controls for byte tasks."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

CONTROL_PARAMETER_BUDGET = 129_600
VOCAB_SIZE = 256


class ParameterMatchedGRU(nn.Module):
    """127-state GRU with 448 fixed-zero recurrent weights and tied byte embeddings."""

    hidden_size = 127
    fixed_recurrent_zeros = 448

    def __init__(self) -> None:
        super().__init__()
        h = self.hidden_size
        self.embedding = nn.Embedding(VOCAB_SIZE, h)
        self.weight_ih = nn.Parameter(torch.empty(3 * h, h))
        self.bias_ih = nn.Parameter(torch.zeros(3 * h))
        self.bias_hh = nn.Parameter(torch.zeros(3 * h))
        recurrent_total = 3 * h * h
        frozen_indices = torch.div(
            torch.arange(self.fixed_recurrent_zeros) * recurrent_total,
            self.fixed_recurrent_zeros,
            rounding_mode="floor",
        )
        trainable_mask = torch.ones(recurrent_total, dtype=torch.bool)
        trainable_mask[frozen_indices] = False
        self.register_buffer(
            "hh_trainable_indices",
            trainable_mask.nonzero(as_tuple=False).flatten(),
        )
        self.weight_hh_values = nn.Parameter(
            torch.empty(recurrent_total - self.fixed_recurrent_zeros)
        )
        self.reset_parameters()
        if self.count_parameters() != CONTROL_PARAMETER_BUDGET:
            raise RuntimeError("GRU control parameter budget mismatch")

    def reset_parameters(self) -> None:
        h = self.hidden_size
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        bound = 1.0 / math.sqrt(h)
        nn.init.uniform_(self.weight_ih, -bound, bound)
        nn.init.uniform_(self.weight_hh_values, -bound, bound)
        nn.init.zeros_(self.bias_ih)
        nn.init.zeros_(self.bias_hh)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _weight_hh(self) -> Tensor:
        total = 3 * self.hidden_size * self.hidden_size
        flat = self.weight_hh_values.new_zeros(total)
        flat = flat.index_copy(0, self.hh_trainable_indices, self.weight_hh_values)
        return flat.view(3 * self.hidden_size, self.hidden_size)

    def forward(
        self,
        input_ids: Tensor,
        state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a rank-2 torch.long tensor")
        batch = input_ids.shape[0]
        if state is None:
            state = self.embedding.weight.new_zeros((batch, self.hidden_size))
        elif state.shape != (batch, self.hidden_size):
            raise ValueError("invalid GRU state shape")
        weight_hh = self._weight_hh()
        outputs = []
        for token_ids in input_ids.unbind(dim=1):
            embedded = self.embedding(token_ids)
            input_gates = F.linear(embedded, self.weight_ih, self.bias_ih)
            hidden_gates = F.linear(state, weight_hh, self.bias_hh)
            input_reset, input_update, input_new = input_gates.chunk(3, dim=-1)
            hidden_reset, hidden_update, hidden_new = hidden_gates.chunk(3, dim=-1)
            reset = torch.sigmoid(input_reset + hidden_reset)
            update = torch.sigmoid(input_update + hidden_update)
            candidate = torch.tanh(input_new + reset * hidden_new)
            state = (1.0 - update) * candidate + update * state
            outputs.append(F.linear(state, self.embedding.weight).unsqueeze(1))
        if not outputs:
            return self.embedding.weight.new_empty((batch, 0, VOCAB_SIZE)), state
        return torch.cat(outputs, dim=1), state


class ParameterMatchedMLP(nn.Module):
    """Three-byte causal-window MLP with tied byte input/output embeddings."""

    embedding_size = 64
    hidden_size = 440
    context_size = 3
    position_bias_size = 24

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, self.embedding_size)
        self.position_bias = nn.Parameter(
            torch.zeros(self.context_size, self.position_bias_size)
        )
        self.fc1 = nn.Linear(self.context_size * self.embedding_size, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, self.embedding_size)
        if self.count_parameters() != CONTROL_PARAMETER_BUDGET:
            raise RuntimeError("MLP control parameter budget mismatch")

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        input_ids: Tensor,
        state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a rank-2 torch.long tensor")
        batch, sequence = input_ids.shape
        if state is None:
            history = input_ids.new_empty((batch, 0))
        else:
            if state.ndim != 2 or state.shape[0] != batch or state.shape[1] > 2:
                raise ValueError("MLP state must contain at most two prior token IDs")
            history = state
        combined = torch.cat((history, input_ids), dim=1)
        history_length = history.shape[1]
        outputs = []
        for offset in range(sequence):
            end = history_length + offset + 1
            window = combined[:, max(0, end - self.context_size):end]
            if window.shape[1] < self.context_size:
                padding = input_ids.new_zeros((batch, self.context_size - window.shape[1]))
                window = torch.cat((padding, window), dim=1)
            embedded = self.embedding(window)
            biased = embedded[:, :, :self.position_bias_size] + self.position_bias.unsqueeze(0)
            embedded = torch.cat((biased, embedded[:, :, self.position_bias_size:]), dim=-1)
            hidden = F.gelu(self.fc1(embedded.reshape(batch, -1)))
            hidden = F.gelu(self.fc2(hidden))
            outputs.append(F.linear(hidden, self.embedding.weight).unsqueeze(1))
        next_state = combined[:, -2:] if combined.shape[1] >= 2 else combined
        if not outputs:
            return self.embedding.weight.new_empty((batch, 0, VOCAB_SIZE)), next_state
        return torch.cat(outputs, dim=1), next_state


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
