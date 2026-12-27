"""Exact-budget explicit key/value episodic memory (Candidate C).

Keys and values are encoded by separate projections and stored in separate
memory fields. Query vectors address key slots; retrieved value vectors are
decoded through the tied byte embedding.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

VOCAB_SIZE = 256
HIDDEN_SIZE = 216
MEMORY_WIDTH = 32
MEMORY_PARAMETER_BUDGET = 129_600


class ExplicitKVMemoryModel(nn.Module):
    """Explicit slot memory with independent K/Q/V encoders and V decoder."""

    def __init__(self, read_mode: str = "learned") -> None:
        super().__init__()
        if read_mode not in {
            "learned", "disabled", "shuffled_values", "random_read",
            "position_only", "latest_slot", "permuted_values", "no_write",
            "first_slot", "query_modulo_slot", "query_code_mod_slot",
        }:
            raise ValueError(f"unsupported read mode: {read_mode}")
        self.read_mode = read_mode
        self.embedding = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
        self.recurrent = nn.Parameter(torch.empty(HIDDEN_SIZE, HIDDEN_SIZE))
        self.key_encoder = nn.Linear(HIDDEN_SIZE, MEMORY_WIDTH, bias=False)
        self.query_encoder = nn.Linear(HIDDEN_SIZE, MEMORY_WIDTH, bias=False)
        self.value_encoder = nn.Linear(HIDDEN_SIZE, MEMORY_WIDTH, bias=False)
        self.value_decoder = nn.Linear(MEMORY_WIDTH, HIDDEN_SIZE, bias=False)
        self.reset_parameters()
        if self.count_parameters() != MEMORY_PARAMETER_BUDGET:
            raise RuntimeError(
                f"Candidate C parameter mismatch: {self.count_parameters()} "
                f"!= {MEMORY_PARAMETER_BUDGET}"
            )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.recurrent)
        for layer in (
            self.key_encoder, self.query_encoder,
            self.value_encoder, self.value_decoder,
        ):
            nn.init.xavier_uniform_(layer.weight)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_manifest(self) -> dict[str, Any]:
        return {
            "budget": MEMORY_PARAMETER_BUDGET,
            "trainable_scalars": self.count_parameters(),
            "parameters": [
                {"name": name, "shape": list(p.shape), "numel": p.numel()}
                for name, p in self.named_parameters()
            ],
            "tied_byte_input_output_embedding": True,
            "separate_key_query_value_encoders": True,
            "separate_value_decoder": True,
            "runtime_memory_fields": ["key", "value"],
        }

    def empty_memory(self, batch_size: int, device: torch.device) -> Tensor:
        return self.embedding.weight.new_empty((batch_size, 0, 2, MEMORY_WIDTH), device=device)

    def _span_state(self, token_ids: Tensor, prefix: str) -> Tensor:
        if token_ids.ndim != 2 or token_ids.dtype != torch.long:
            raise ValueError("span token IDs must be rank-2 torch.long")
        if token_ids.shape[1] < 1:
            raise ValueError("span must contain at least one byte")
        prefix_ids = torch.full(
            (token_ids.shape[0], 1), ord(prefix), dtype=torch.long, device=token_ids.device
        )
        sequence = torch.cat((prefix_ids, token_ids), dim=1)
        state = self.embedding.weight.new_zeros((token_ids.shape[0], HIDDEN_SIZE))
        for ids in sequence.unbind(dim=1):
            embedded = self.embedding(ids)
            state = torch.tanh(embedded + state + state @ self.recurrent.t())
        return state

    def write(self, memory: Tensor, key_ids: Tensor, value_ids: Tensor) -> Tensor:
        """Write one independently encoded key/value pair into every batch row."""
        if memory.ndim != 4 or memory.shape[2:] != (2, MEMORY_WIDTH):
            raise ValueError("memory must have shape [batch, slots, 2, 32]")
        if key_ids.shape[0] != memory.shape[0] or value_ids.shape[0] != memory.shape[0]:
            raise ValueError("key/value batch dimensions must match memory")
        key_state = self._span_state(key_ids, "K")
        value_state = self._span_state(value_ids, "V")
        key = F.normalize(self.key_encoder(key_state), dim=-1)
        value = self.value_encoder(value_state)
        slot = torch.stack((key, value), dim=1).unsqueeze(1)
        return torch.cat((memory, slot), dim=1)

    def read(
        self, memory: Tensor, query_ids: Tensor, read_mode: str | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return byte logits and slot weights for a query in each batch row."""
        mode = read_mode or self.read_mode
        if mode not in {
            "learned", "disabled", "shuffled_values", "random_read",
            "position_only", "latest_slot", "permuted_values", "no_write",
            "first_slot", "query_modulo_slot", "query_code_mod_slot",
        }:
            raise ValueError(f"unsupported read mode: {mode}")
        if memory.ndim != 4 or memory.shape[2:] != (2, MEMORY_WIDTH):
            raise ValueError("memory must have shape [batch, slots, 2, 32]")
        if query_ids.ndim != 2 or query_ids.dtype != torch.long:
            raise ValueError("query IDs must be rank-2 torch.long")
        batch, slots = memory.shape[:2]
        if query_ids.shape[0] != batch:
            raise ValueError("query batch dimension must match memory")
        query_state = self._span_state(query_ids, "Q")
        if slots == 0 or mode in {"disabled", "no_write"}:
            weights = memory.new_zeros((batch, slots))
            decoded = self.value_decoder(self.value_encoder(query_state))
        else:
            query = F.normalize(self.query_encoder(query_state), dim=-1)
            keys, values = memory[:, :, 0, :], memory[:, :, 1, :]
            scores = torch.einsum("bd,bmd->bm", query, keys) * math.sqrt(MEMORY_WIDTH)
            if mode == "learned":
                weights = torch.softmax(scores, dim=-1)
            elif mode == "latest_slot":
                weights = F.one_hot(
                    torch.full(
                        (batch,), slots - 1, dtype=torch.long,
                        device=query_ids.device,
                    ),
                    num_classes=slots,
                ).to(memory.dtype)
            elif mode == "permuted_values":
                weights = torch.softmax(scores, dim=-1)
                permutation = torch.randperm(slots, device=values.device)
                values = values[:, permutation, :]
            elif mode == "shuffled_values":
                weights = torch.softmax(scores, dim=-1)
                values = values.roll(shifts=1, dims=1) if slots > 1 else values
            elif mode in {"position_only", "first_slot"}:
                weights = F.one_hot(
                    torch.zeros(batch, dtype=torch.long, device=query_ids.device),
                    num_classes=slots,
                ).to(memory.dtype)
            else:
                indices = torch.remainder(query_ids[:, 0], slots)
                weights = F.one_hot(indices, num_classes=slots).to(memory.dtype)
            retrieved = torch.einsum("bm,bmd->bd", weights, values)
            decoded = self.value_decoder(retrieved)
        logits = decoded @ self.embedding.weight.t()
        return logits, weights
