"""Reusable fact-slot key retrieval and parameter-free source-span copying."""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence


def _encode_strings(strings: list[str], encoder: SharedKeyEncoder, device: torch.device) -> Tensor:
    if not strings or any(not value for value in strings):
        raise ValueError("key strings must be a non-empty list of non-empty strings")
    encoded = [list(value.encode("utf-8")) for value in strings]
    lengths = torch.tensor([len(value) for value in encoded], dtype=torch.long)
    width = int(lengths.max().item())
    token_ids = torch.zeros((len(encoded), width), dtype=torch.long, device=device)
    for index, value in enumerate(encoded):
        token_ids[index, :len(value)] = torch.tensor(value, dtype=torch.long, device=device)
    return encoder(token_ids, lengths)


class SharedKeyEncoder(nn.Module):
    """Byte-level bidirectional GRU shared by query keys and fact keys."""

    def __init__(self, embedding_dim: int = 32, hidden_dim: int = 32) -> None:
        super().__init__()
        if embedding_dim < 1 or hidden_dim < 1:
            raise ValueError("embedding_dim and hidden_dim must be positive")
        self.embedding = nn.Embedding(256, embedding_dim, padding_idx=0)
        self.encoder = nn.GRU(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)

    def forward(self, token_ids: Tensor, lengths: Tensor) -> Tensor:
        if token_ids.ndim != 2 or lengths.ndim != 1 or token_ids.shape[0] != lengths.shape[0]:
            raise ValueError("token_ids must be [batch, bytes] and lengths must be [batch]")
        if bool((lengths <= 0).any()) or bool((lengths > token_ids.shape[1]).any()):
            raise ValueError("all key byte lengths must be within the padded sequence")
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.encoder(packed)
        joined = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        return self.norm(joined)


class FactSlotRetriever(nn.Module):
    """Learned content addressing over one encoded key slot per fact."""

    def __init__(self, embedding_dim: int = 32, hidden_dim: int = 32) -> None:
        super().__init__()
        self.key_encoder = SharedKeyEncoder(embedding_dim, hidden_dim)
        self.logit_scale = nn.Parameter(torch.tensor(2.0))
        self.route = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(
        self,
        query_keys: list[str],
        fact_keys: list[list[str]],
        device: torch.device | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not query_keys or len(query_keys) != len(fact_keys):
            raise ValueError("query_keys and fact_keys must be non-empty and batch-aligned")
        if any(not keys for keys in fact_keys):
            raise ValueError("every example must contain at least one fact key")
        actual_device = device or next(self.parameters()).device
        if actual_device != next(self.parameters()).device:
            raise ValueError("input device must match FactSlotRetriever parameter device")

        batch_size = len(query_keys)
        max_facts = max(len(keys) for keys in fact_keys)
        query_vectors = F.normalize(
            _encode_strings(query_keys, self.key_encoder, actual_device), dim=-1
        )

        flat_keys: list[str] = []
        valid: list[bool] = []
        for keys in fact_keys:
            flat_keys.extend(keys)
            valid.extend([True] * len(keys))
            flat_keys.extend([keys[0]] * (max_facts - len(keys)))
            valid.extend([False] * (max_facts - len(keys)))
        fact_vectors = F.normalize(
            _encode_strings(flat_keys, self.key_encoder, actual_device), dim=-1
        ).view(batch_size, max_facts, -1)

        raw_scores = torch.einsum("bd,bnd->bn", query_vectors, fact_vectors)
        valid_mask = torch.tensor(valid, dtype=torch.bool, device=actual_device).view(
            batch_size, max_facts
        )
        raw_scores = raw_scores.masked_fill(~valid_mask, -1e4)
        top_values = raw_scores.topk(k=min(2, max_facts), dim=-1).values
        top1 = top_values[:, 0]
        margin = top1 - top_values[:, 1] if max_facts > 1 else torch.ones_like(top1)
        route_logits = self.route(torch.stack((top1, margin), dim=-1)).squeeze(-1)
        logits = raw_scores * self.logit_scale.exp().clamp(max=100.0)
        return logits, route_logits, raw_scores

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


def copy_value_span(
    source: bytes,
    value_spans: Sequence[tuple[int, int]],
    selected_index: int,
) -> bytes | None:
    """Copy the exact raw UTF-8 value bytes from a selected source span.

    Spans are half-open byte offsets into the original source. A negative index
    represents abstention and returns None; no trainable parameters are added.
    """
    if selected_index == -1:
        return None
    if selected_index < 0 or selected_index >= len(value_spans):
        raise IndexError("selected fact-slot index is out of range")
    start, end = value_spans[selected_index]
    if start < 0 or end <= start or end > len(source):
        raise ValueError("value span is invalid for the source byte string")
    return source[start:end]
