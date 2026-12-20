"""Packed, bounded-memory IVF search for ANC-native evidence addresses.

Adaptive probing uses a spherical-cap upper bound for every unprobed cluster.
The search stops only when the current kth score is strictly above all
remaining bounds, so the result is exact for the packed INT4 keys.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class IVFSearchStats:
    probes: int
    scanned: int
    max_decode_rows: int
    certified: bool


@dataclass(frozen=True)
class IVFSearchResult:
    indices: Tensor
    scores: Tensor
    stats: IVFSearchStats


class ANCEvidenceIVFIndex:
    """Spherical IVF over packed INT4 unit vectors."""

    def __init__(
        self,
        keys: Tensor,
        *,
        bank: Any = None,
        clusters: int = 512,
        train_size: int = 32_768,
        block_size: int = 1_024,
        build_block: int = 4_096,
        kmeans_iterations: int = 10,
        seed: int = 17,
    ) -> None:
        if keys.ndim != 2 or keys.shape[0] < 1 or keys.shape[1] < 2:
            raise ValueError("keys must be a nonempty [N,D] matrix")
        if keys.shape[1] % 2:
            raise ValueError("INT4 packing requires an even feature dimension")
        if min(clusters, train_size, block_size, build_block, kmeans_iterations) < 1:
            raise ValueError("index dimensions and iteration counts must be positive")
        if not bool(torch.isfinite(keys).all()):
            raise ValueError("keys must be finite")
        self.n, self.dimension = int(keys.shape[0]), int(keys.shape[1])
        self.block_size = int(block_size)
        self._bank = bank
        self._bank_version = getattr(bank, "_next_id", None)

        normalized = F.normalize(keys.detach().to(device="cpu", dtype=torch.float32), dim=-1)
        packed = self._encode(normalized)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        sample_count = min(self.n, train_size)
        sample_ids = torch.randperm(self.n, generator=generator)[:sample_count]
        train = self._decode(packed[sample_ids])
        cluster_count = min(clusters, sample_count)
        centers = train[:cluster_count].clone()

        for _ in range(kmeans_iterations):
            assignments = (train @ centers.T).argmax(dim=-1)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignments, train)
            counts = torch.bincount(assignments, minlength=cluster_count)
            populated = counts > 0
            centers[populated] = F.normalize(sums[populated], dim=-1)

        labels = torch.empty(self.n, dtype=torch.long)
        radii = torch.zeros(cluster_count, dtype=torch.float32)
        for start in range(0, self.n, build_block):
            end = min(start + build_block, self.n)
            decoded = self._decode(packed[start:end])
            assigned = (decoded @ centers.T).argmax(dim=-1)
            labels[start:end] = assigned
            chosen_centers = centers[assigned]
            cosines = (decoded * chosen_centers).sum(dim=-1).clamp(-1.0, 1.0)
            angles = torch.acos(cosines)
            radii.scatter_reduce_(
                0, assigned, angles, reduce="amax", include_self=True,
            )
        # Float32 guard: inflate each computed cap, and slightly lower
        # query-centroid angles when deriving upper bounds.
        radii = (radii + 1e-5).clamp(max=torch.pi)

        order = torch.argsort(labels, stable=True)
        self.ids = order.to(torch.int32)
        self.code = packed[order].contiguous()
        counts = torch.bincount(labels, minlength=cluster_count)
        self.offsets = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
        self.valid = torch.nonzero(counts, as_tuple=False).flatten()
        self.centers = centers.contiguous()
        self.radii = radii.contiguous()

    @staticmethod
    def _encode(keys: Tensor) -> Tensor:
        if keys.ndim != 2 or keys.shape[1] % 2:
            raise ValueError("INT4 packing requires an even-dimensional matrix")
        quantized = torch.round(keys * 14.0).clamp(-7, 7).to(torch.int16) + 7
        return (
            (quantized[:, 0::2] << 4) | quantized[:, 1::2]
        ).to(torch.uint8)

    @staticmethod
    def _decode(code: Tensor) -> Tensor:
        if code.dtype != torch.uint8 or code.ndim != 2:
            raise ValueError("packed codes must be a uint8 matrix")
        values = code.to(torch.int16)
        high = (values >> 4).to(torch.float32) - 7.0
        low = (values & 15).to(torch.float32) - 7.0
        unpacked = torch.empty(
            (code.shape[0], code.shape[1] * 2), dtype=torch.float32,
        )
        unpacked[:, 0::2] = high
        unpacked[:, 1::2] = low
        return F.normalize(unpacked, dim=-1)

    @property
    def resident_bytes(self) -> int:
        return sum(
            value.numel() * value.element_size()
            for value in (self.code, self.ids, self.centers, self.offsets, self.valid, self.radii)
        )

    @property
    def occupied_clusters(self) -> int:
        return int(self.valid.numel())

    def materialize_keys(self, *, block_size: int | None = None) -> Tensor:
        """Reconstruct decoded semantic keys in original bank row order."""
        block = self.block_size if block_size is None else block_size
        if block < 1:
            raise ValueError("block_size must be positive")
        keys = torch.empty((self.n, self.dimension), dtype=torch.float32)
        for start in range(0, self.n, block):
            end = min(start + block, self.n)
            decoded = self._decode(self.code[start:end])
            keys[self.ids[start:end].long()] = decoded
        return keys

    @staticmethod
    def _merge_topk(
        left_scores: Tensor,
        left_ids: Tensor,
        right_scores: Tensor,
        right_ids: Tensor,
        *,
        top_k: int,
    ) -> tuple[Tensor, Tensor]:
        """Deterministic streaming merge ordered by score desc, ID asc."""
        scores = torch.cat((left_scores, right_scores))
        ids = torch.cat((left_ids, right_ids))
        by_id = torch.argsort(ids, stable=True)
        by_score = torch.argsort(scores[by_id], descending=True, stable=True)
        chosen = by_id[by_score[:top_k]]
        return scores[chosen], ids[chosen]

    def search(
        self,
        query: Tensor,
        *,
        top_k: int = 2,
        nprobe: int = 4,
        adaptive: bool = False,
    ) -> IVFSearchResult:
        if top_k < 1 or nprobe < 0:
            raise ValueError("top_k must be positive and nprobe nonnegative")
        if query.ndim != 1 or query.numel() != self.dimension:
            raise ValueError("query must be a vector matching the index dimension")
        query = query.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(query).all()):
            raise ValueError("query must be finite")
        query_norm = torch.linalg.vector_norm(query)
        if float(query_norm) <= 1e-12:
            # Every cosine score is exactly zero. Preserve deterministic
            # original-ID tie-breaking without scanning any list.
            count = min(top_k, self.n)
            return IVFSearchResult(
                indices=torch.arange(count, dtype=torch.long),
                scores=torch.zeros(count, dtype=torch.float32),
                stats=IVFSearchStats(
                    probes=0, scanned=0, max_decode_rows=0, certified=True,
                ),
            )
        query = query / query_norm

        center_scores = (self.centers[self.valid] @ query).clamp(-1.0, 1.0)
        center_angles = (torch.acos(center_scores) - 1e-5).clamp_min(0.0)
        upper_bounds = torch.cos(
            (center_angles - self.radii[self.valid]).clamp_min(0.0),
        )
        cluster_order = torch.argsort(upper_bounds, descending=True, stable=True)
        ordered_clusters = self.valid[cluster_order]
        ordered_upper = upper_bounds[cluster_order]

        if adaptive and nprobe == 0:
            min_probes = 1
        elif nprobe == 0:
            min_probes = self.occupied_clusters
        else:
            min_probes = min(nprobe, self.occupied_clusters)
        probe_limit = self.occupied_clusters if adaptive else min_probes
        effective_k = min(top_k, self.n)

        best_scores = torch.empty(0, dtype=torch.float32)
        best_ids = torch.empty(0, dtype=torch.long)
        scanned = 0
        max_rows = 0
        certified = False
        probes = 0

        for cluster_position in range(probe_limit):
            cluster_id = int(ordered_clusters[cluster_position])
            lo = int(self.offsets[cluster_id])
            hi = int(self.offsets[cluster_id + 1])

            # Keep only the cluster-local top-k as blocks are decoded. The
            # working set is O(block_size + k), even for a very large list.
            cluster_best_scores = torch.empty(0, dtype=torch.float32)
            cluster_best_ids = torch.empty(0, dtype=torch.long)
            for start in range(lo, hi, self.block_size):
                end = min(start + self.block_size, hi)
                decoded = self._decode(self.code[start:end])
                block_scores = decoded @ query
                block_ids = self.ids[start:end].long()
                cluster_best_scores, cluster_best_ids = self._merge_topk(
                    cluster_best_scores,
                    cluster_best_ids,
                    block_scores,
                    block_ids,
                    top_k=effective_k,
                )
                scanned += end - start
                max_rows = max(max_rows, end - start)

            best_scores, best_ids = self._merge_topk(
                best_scores,
                best_ids,
                cluster_best_scores,
                cluster_best_ids,
                top_k=effective_k,
            )
            probes += 1

            if probes == self.occupied_clusters:
                certified = True
                break
            if adaptive and probes >= min_probes and best_scores.numel() >= effective_k:
                next_upper = ordered_upper[probes]
                if float(best_scores[-1]) > float(next_upper):
                    certified = True
                    break

        if best_scores.numel() == 0:
            raise RuntimeError("IVF search did not inspect any populated cluster")
        return IVFSearchResult(
            indices=best_ids,
            scores=best_scores,
            stats=IVFSearchStats(
                probes=probes,
                scanned=scanned,
                max_decode_rows=max_rows,
                certified=certified,
            ),
        )

    def retrieve(
        self,
        query: Tensor,
        *,
        top_k: int = 2,
        nprobe: int = 4,
        adaptive: bool = False,
    ):
        if self._bank is None:
            raise RuntimeError("this IVF index is not attached to an evidence bank")
        if (
            self._bank._ivf_index is not self
            or self._bank._next_id != self._bank_version
        ):
            raise RuntimeError("evidence bank changed after IVF build; rebuild the index")
        from agi_ai.anc_evidence_bank import EvidenceHit

        result = self.search(query, top_k=top_k, nprobe=nprobe, adaptive=adaptive)
        return tuple(
            EvidenceHit(
                note_id=self._bank._entries[int(index)]["note_id"],
                position=self._bank._entries[int(index)]["position"],
                score=float(score),
                priority=float(self._bank._entries[int(index)]["priority"]),
            )
            for index, score in zip(result.indices, result.scores, strict=True)
        )
