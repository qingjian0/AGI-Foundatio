"""ANC-native sparse evidence archive with residual-gated writes and native replay.

The archive is non-parametric: it stores raw byte spans and two addresses
computed from the ANC model's own hidden stream and fast/slow state residual.
Query selection runs on a disposable state branch; selected notes are replayed
from the caller's base state before the query is processed for its answer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

SCHEMA = "anc-evidence-bank-v1"


@dataclass(frozen=True)
class EvidenceHit:
    note_id: int
    position: int
    score: float
    priority: float


@dataclass(frozen=True)
class EvidenceAnswer:
    logits: Tensor
    state: Any
    hits: tuple[EvidenceHit, ...]
    replay_tokens: Tensor


class ANCEvidenceBank:
    """Bounded archive of raw notes addressed by native ANC state features.

    Write priority combines recurrent novelty (fast minus slow memory) with
    semantic diversity. Retrieval defaults to semantic-first addressing with
    an optional dynamic-residual contribution. The archive stores CPU tensors
    to keep persistent notes off the accelerator between reads.
    """

    def __init__(
        self,
        *,
        capacity: int = 128,
        max_note_tokens: int = 128,
        semantic_weight: float = 1.0,
        dynamic_weight: float = 0.0,
    ) -> None:
        if capacity < 1 or max_note_tokens < 1:
            raise ValueError("capacity and max_note_tokens must be positive")
        if (
            not math.isfinite(semantic_weight) or not math.isfinite(dynamic_weight)
            or semantic_weight < 0 or dynamic_weight < 0
            or semantic_weight + dynamic_weight <= 0
        ):
            raise ValueError("address weights must be finite, nonnegative, and nonzero")
        total = semantic_weight + dynamic_weight
        self.capacity = capacity
        self.max_note_tokens = max_note_tokens
        self.semantic_weight = semantic_weight / total
        self.dynamic_weight = dynamic_weight / total
        self._entries: list[dict[str, Any]] = []
        self._next_id = 0
        self._feature_dim: int | None = None
        self._ivf_index = None

    @staticmethod
    def _unit(value: Tensor, name: str) -> Tensor:
        if value.ndim != 1 or value.numel() == 0:
            raise ValueError(f"{name} must be a nonempty vector")
        value = value.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must be finite")
        norm = torch.linalg.vector_norm(value)
        if float(norm) <= 1e-12:
            return torch.zeros_like(value)
        return value / norm

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def feature_dim(self) -> int | None:
        return self._feature_dim

    @property
    def estimated_storage_bytes(self) -> int:
        total = self._ivf_index.resident_bytes if self._ivf_index is not None else 0
        for entry in self._entries:
            total += entry["tokens"].numel() * entry["tokens"].element_size()
            if self._ivf_index is None:
                total += entry["semantic"].numel() * entry["semantic"].element_size()
            if entry["dynamic"] is not None:
                total += entry["dynamic"].numel() * entry["dynamic"].element_size()
            total += 8 + 8 + 4
        return total

    def build_ivf_index(
        self,
        *,
        clusters: int = 512,
        train_size: int = 32_768,
        block_size: int = 1_024,
        build_block: int = 4_096,
        seed: int = 17,
        compress: bool = True,
    ):
        """Build a packed semantic index; optionally discard resident FP32 keys."""
        if not self._entries:
            raise ValueError("cannot index an empty evidence bank")
        if self.dynamic_weight != 0.0:
            raise ValueError("packed IVF currently requires semantic-only addressing")
        from agi_ai.anc_evidence_ivf import ANCEvidenceIVFIndex

        if self._ivf_index is not None:
            self._restore_ivf_keys()
        self._entries.sort(key=lambda row: (row["position"], row["note_id"]))
        keys = torch.stack([row["semantic"] for row in self._entries])
        index = ANCEvidenceIVFIndex(
            keys,
            bank=self,
            clusters=clusters,
            train_size=train_size,
            block_size=block_size,
            build_block=build_block,
            seed=seed,
        )
        self._ivf_index = index
        if compress:
            for row in self._entries:
                row["semantic"] = None
                row["dynamic"] = None
        return index

    def _restore_ivf_keys(self) -> None:
        if self._ivf_index is None:
            return
        keys = self._ivf_index.materialize_keys()
        for row, key in zip(self._entries, keys, strict=True):
            row["semantic"] = key
            if row["dynamic"] is None:
                row["dynamic"] = torch.zeros_like(key)
        self._ivf_index = None

    def write(
        self,
        token_ids: Tensor,
        semantic_feature: Tensor,
        fast_state: Tensor,
        slow_state: Tensor,
        *,
        position: int,
    ) -> bool:
        """Commit one raw byte span using the model-native feature pair."""
        if token_ids.ndim != 1 or token_ids.dtype != torch.long:
            raise ValueError("token_ids must be a one-dimensional torch.long tensor")
        if not 1 <= token_ids.numel() <= self.max_note_tokens:
            raise ValueError("note length must be within max_note_tokens")
        if token_ids.numel() and (
            bool((token_ids < 0).any()) or bool((token_ids > 255).any())
        ):
            raise ValueError("note token IDs must be bytes in [0, 255]")
        if type(position) is not int or position < 0:
            raise ValueError("position must be a nonnegative integer")
        semantic = self._unit(semantic_feature, "semantic_feature")
        fast = fast_state.detach().to(device="cpu", dtype=torch.float32)
        slow = slow_state.detach().to(device="cpu", dtype=torch.float32)
        if fast.ndim != 1 or slow.shape != fast.shape or fast.numel() != semantic.numel():
            raise ValueError("fast/slow states must be vectors matching semantic_feature")
        if not bool(torch.isfinite(fast).all()) or not bool(torch.isfinite(slow).all()):
            raise ValueError("fast/slow states must be finite")
        dynamic = self._unit(fast - slow, "fast_slow_residual")
        if self._feature_dim is None:
            self._feature_dim = semantic.numel()
        elif semantic.numel() != self._feature_dim:
            raise ValueError("feature dimension differs from the existing archive")

        tokens = token_ids.detach().to(device="cpu", dtype=torch.long).clone()
        if any(torch.equal(tokens, entry["tokens"]) for entry in self._entries):
            return False

        self._restore_ivf_keys()
        if self._entries:
            keys = torch.stack([entry["semantic"] for entry in self._entries])
            redundancy = float((keys @ semantic).clamp_min(0).amax())
        else:
            redundancy = 0.0
        novelty = float(torch.linalg.vector_norm(fast - slow)) / math.sqrt(semantic.numel())
        priority = novelty * (0.25 + 0.75 * (1.0 - min(redundancy, 1.0)))

        entry = {
            "note_id": self._next_id,
            "position": position,
            "tokens": tokens,
            "semantic": semantic,
            "dynamic": dynamic,
            "priority": priority,
        }
        self._next_id += 1
        if len(self._entries) < self.capacity:
            self._entries.append(entry)
            return True

        weakest = min(
            range(len(self._entries)),
            key=lambda i: (self._entries[i]["priority"], -self._entries[i]["position"]),
        )
        if priority <= self._entries[weakest]["priority"]:
            return False
        self._entries[weakest] = entry
        return True

    def retrieve(
        self,
        semantic_query: Tensor,
        fast_query: Tensor,
        slow_query: Tensor,
        *,
        top_k: int = 2,
        ivf_nprobe: int = 4,
        ivf_adaptive: bool = False,
    ) -> tuple[EvidenceHit, ...]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not self._entries:
            return ()
        semantic = self._unit(semantic_query, "semantic_query")
        fast = fast_query.detach().to(device="cpu", dtype=torch.float32)
        slow = slow_query.detach().to(device="cpu", dtype=torch.float32)
        if fast.ndim != 1 or slow.shape != fast.shape or fast.numel() != semantic.numel():
            raise ValueError("query fast/slow states must match semantic query")
        if not bool(torch.isfinite(fast).all()) or not bool(torch.isfinite(slow).all()):
            raise ValueError("query fast/slow states must be finite")
        if semantic.numel() != self._feature_dim:
            raise ValueError("query feature dimension differs from archive")
        if self._ivf_index is not None:
            return self._ivf_index.retrieve(
                semantic, top_k=top_k, nprobe=ivf_nprobe, adaptive=ivf_adaptive,
            )
        dynamic = self._unit(fast - slow, "query_fast_slow_residual")
        semantic_keys = torch.stack([entry["semantic"] for entry in self._entries])
        dynamic_keys = torch.stack([entry["dynamic"] for entry in self._entries])
        scores = (
            self.semantic_weight * (semantic_keys @ semantic)
            + self.dynamic_weight * (dynamic_keys @ dynamic)
        )
        order = sorted(
            range(len(self._entries)),
            key=lambda i: (
                -float(scores[i]), self._entries[i]["position"], self._entries[i]["note_id"],
            ),
        )[:top_k]
        return tuple(
            EvidenceHit(
                note_id=self._entries[i]["note_id"],
                position=self._entries[i]["position"],
                score=float(scores[i]),
                priority=float(self._entries[i]["priority"]),
            )
            for i in order
        )

    def replay_tokens(
        self,
        hits: tuple[EvidenceHit, ...],
        *,
        separator_byte: int | None = 10,
    ) -> Tensor:
        if separator_byte is not None and not 0 <= separator_byte <= 255:
            raise ValueError("separator_byte must be a byte or None")
        by_id = {entry["note_id"]: entry for entry in self._entries}
        selected = []
        for hit in sorted(hits, key=lambda h: (h.position, h.note_id)):
            if hit.note_id not in by_id:
                raise ValueError("retrieval hit refers to an evicted note")
            selected.append(by_id[hit.note_id]["tokens"])
        if not selected:
            return torch.empty(0, dtype=torch.long)
        pieces = []
        for i, tokens in enumerate(selected):
            if i and separator_byte is not None:
                pieces.append(torch.tensor([separator_byte], dtype=torch.long))
            pieces.append(tokens)
        return torch.cat(pieces)

    def to_dict(self) -> dict[str, Any]:
        semantic_rows = (
            self._ivf_index.materialize_keys()
            if self._ivf_index is not None else None
        )
        return {
            "schema_version": SCHEMA,
            "config": {
                "capacity": self.capacity,
                "max_note_tokens": self.max_note_tokens,
                "semantic_weight": self.semantic_weight,
                "dynamic_weight": self.dynamic_weight,
            },
            "next_id": self._next_id,
            "feature_dim": self._feature_dim,
            "entries": [
                {
                    "note_id": entry["note_id"],
                    "position": entry["position"],
                    "tokens": entry["tokens"].tolist(),
                    "semantic": (
                        semantic_rows[index].tolist()
                        if semantic_rows is not None else entry["semantic"].tolist()
                    ),
                    "dynamic": (
                        entry["dynamic"].tolist()
                        if entry["dynamic"] is not None
                        else [0.0] * int(self._feature_dim or 0)
                    ),
                    "priority": entry["priority"],
                }
                for index, entry in enumerate(self._entries)
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ANCEvidenceBank:
        if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA:
            raise ValueError("unsupported evidence bank schema")
        config = payload.get("config")
        if not isinstance(config, dict):
            raise TypeError("evidence bank config is missing or invalid")
        bank = cls(**config)
        entries = payload.get("entries")
        if not isinstance(entries, list) or len(entries) > bank.capacity:
            raise ValueError("evidence bank entries exceed capacity")
        note_ids: set[int] = set()
        for row in entries:
            tokens = torch.tensor(row["tokens"], dtype=torch.long)
            semantic = cls._unit(torch.tensor(row["semantic"]), "semantic")
            dynamic = cls._unit(torch.tensor(row["dynamic"]), "dynamic")
            if (
                semantic.numel() != dynamic.numel()
                or tokens.ndim != 1 or not 1 <= tokens.numel() <= bank.max_note_tokens
                or any(int(token) < 0 or int(token) > 255 for token in tokens)
                or type(row["note_id"]) is not int or type(row["position"]) is not int
                or row["position"] < 0 or not math.isfinite(float(row["priority"]))
                or row["note_id"] in note_ids
            ):
                raise ValueError("invalid evidence bank entry")
            if bank._feature_dim is None:
                bank._feature_dim = semantic.numel()
            elif bank._feature_dim != semantic.numel():
                raise ValueError("inconsistent evidence feature dimensions")
            note_ids.add(row["note_id"])
            bank._entries.append({
                "note_id": row["note_id"],
                "position": row["position"],
                "tokens": tokens,
                "semantic": semantic,
                "dynamic": dynamic,
                "priority": float(row["priority"]),
            })
        next_id = payload.get("next_id")
        if type(next_id) is not int or next_id < 0 or (
            note_ids and next_id <= max(note_ids)
        ):
            raise ValueError("invalid evidence bank next_id")
        bank._next_id = next_id
        if payload.get("feature_dim") != bank._feature_dim:
            raise ValueError("evidence bank feature dimension mismatch")
        return bank


def build_anc_evidence_bank(
    model: Any,
    context_ids: Tensor,
    *,
    note_length: int = 64,
    capacity: int = 128,
    state: Any = None,
) -> tuple[ANCEvidenceBank, Any]:
    """Encode context in causal chunks; archive raw spans with ANC-native addresses."""
    if model.training:
        raise ValueError("build_anc_evidence_bank requires model.eval()")
    if context_ids.ndim != 2 or context_ids.shape[0] != 1 or context_ids.dtype != torch.long:
        raise ValueError("context_ids must have shape [1, sequence] and dtype torch.long")
    if note_length < 1:
        raise ValueError("note_length must be positive")
    bank = ANCEvidenceBank(capacity=capacity, max_note_tokens=note_length)
    current_state = state
    position = 0
    with torch.inference_mode():
        for chunk in context_ids.split(note_length, dim=1):
            if chunk.numel() == 0:
                continue
            _, current_state, features = model(
                chunk, current_state, return_state=True, return_features=True,
            )
            semantic = features[0].mean(dim=0)
            fast = current_state.fast_memory[-1][0].reshape(-1)
            slow = current_state.slow_memory[-1][0].reshape(-1)
            bank.write(chunk[0], semantic, fast, slow, position=position)
            position += chunk.shape[1]
    return bank, current_state


def answer_with_evidence(
    model: Any,
    bank: ANCEvidenceBank,
    query_ids: Tensor,
    *,
    base_state: Any = None,
    top_k: int = 2,
    separator_byte: int | None = 10,
) -> EvidenceAnswer:
    """Probe query on a disposable branch, then replay retrieved notes from base_state."""
    if model.training:
        raise ValueError("answer_with_evidence requires model.eval()")
    if query_ids.ndim != 2 or query_ids.shape[0] != 1 or query_ids.dtype != torch.long:
        raise ValueError("query_ids must have shape [1, sequence] and dtype torch.long")
    with torch.inference_mode():
        _, probe_state, features = model(
            query_ids, base_state, return_state=True, return_features=True,
        )
        semantic = features[0].mean(dim=0)
        fast = probe_state.fast_memory[-1][0].reshape(-1)
        slow = probe_state.slow_memory[-1][0].reshape(-1)
        hits = bank.retrieve(semantic, fast, slow, top_k=top_k)
        replay = bank.replay_tokens(hits, separator_byte=separator_byte).to(query_ids.device)
        combined = torch.cat((replay, query_ids[0])).unsqueeze(0)
        logits, final_state = model(combined, base_state, return_state=True)
        query_logits = logits[:, replay.numel():]
    return EvidenceAnswer(query_logits, final_state, hits, replay)
