"""Persistent local traversal over an ANC packed-IVF evidence index.

This prototype keeps a retrieval cursor across correlated queries. It first
anchors globally, then searches a bounded neighbourhood of the previous
cluster. A confidence/drift gate re-anchors through the ordinary IVF route
when the local neighbourhood no longer explains the query.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from agi_ai.anc_evidence_ivf import ANCEvidenceIVFIndex, IVFSearchResult, IVFSearchStats


@dataclass(frozen=True)
class TraversalCursor:
    """Per-stream navigation state; create one cursor per conversation."""

    cluster_id: int
    last_query: Tensor


@dataclass(frozen=True)
class TraversalStats:
    center_evaluations: int
    reanchored: bool
    local: bool


@dataclass(frozen=True)
class TraversalResult:
    search: IVFSearchResult
    cursor: TraversalCursor
    stats: TraversalStats


@dataclass(frozen=True)
class TraversalEvidenceResult:
    """Evidence-bank hits plus the next per-stream cursor."""

    hits: tuple[object, ...]
    cursor: TraversalCursor
    stats: TraversalStats


class ANCPersistentTraversal:
    """Stateful local router layered over the ANC-native packed IVF index.

    The graph is a k-nearest-centroid adjacency graph. The cursor is only a
    routing hint; it never substitutes for evidence. Selected note IDs still
    come from the packed code vectors and can be replayed through ANC.
    """

    def __init__(
        self,
        index: ANCEvidenceIVFIndex,
        *,
        degree: int = 16,
        local_probe_count: int = 1,
        global_probes: int = 4,
        min_query_similarity: float = 0.15,
        min_local_similarity: float = 0.40,
        min_local_margin: float = 0.015,
    ) -> None:
        if degree < 1 or local_probe_count < 1 or global_probes < 1:
            raise ValueError("degree and probe counts must be positive")
        if not 0 <= min_query_similarity <= 1:
            raise ValueError("min_query_similarity must lie in [0, 1]")
        if not -1 <= min_local_similarity <= 1:
            raise ValueError("min_local_similarity must lie in [-1, 1]")
        if not 0 <= min_local_margin <= 2:
            raise ValueError("min_local_margin must lie in [0, 2]")
        if index.occupied_clusters < 1:
            raise ValueError("index must contain at least one occupied cluster")

        self.index = index
        self.degree = min(degree, max(0, index.occupied_clusters - 1))
        self.local_probe_count = min(local_probe_count, index.occupied_clusters)
        self.global_probes = min(global_probes, index.occupied_clusters)
        self.min_query_similarity = float(min_query_similarity)
        self.min_local_similarity = float(min_local_similarity)
        self.min_local_margin = float(min_local_margin)

        # The dense matrix is only C x C, where C is the coarse cluster count.
        # It is not an N x N memory graph.
        valid = index.valid
        centers = index.centers[valid]
        similarities = centers @ centers.T
        similarities.fill_diagonal_(-torch.inf)
        neighbor_positions = torch.argsort(
            similarities, dim=-1, descending=True, stable=True,
        )[:, : self.degree]
        self.neighbors: dict[int, Tensor] = {
            int(cluster): valid[neighbor_positions[row]].clone()
            for row, cluster in enumerate(valid)
        }
        self._valid_set = set(self.neighbors)

    @staticmethod
    def _normalise_query(query: Tensor, dimension: int) -> Tensor:
        if query.ndim != 1 or query.numel() != dimension:
            raise ValueError("query must be a vector matching the index dimension")
        query = query.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(query).all()):
            raise ValueError("query must be finite")
        norm = torch.linalg.vector_norm(query)
        if float(norm) <= 1e-12:
            return torch.zeros_like(query)
        return query / norm

    def _global_route(
        self, query: Tensor, top_k: int,
    ) -> tuple[IVFSearchResult, int]:
        result = self.index.search(
            query, top_k=top_k, nprobe=self.global_probes, adaptive=False,
        )
        center_scores = self.index.centers[self.index.valid] @ query
        cluster_id = int(self.index.valid[center_scores.argmax()])
        return result, cluster_id

    def _local_search(
        self, query: Tensor, clusters: Tensor, top_k: int,
    ) -> IVFSearchResult:
        effective_k = min(top_k, self.index.n)
        best_scores = torch.empty(0, dtype=torch.float32)
        best_ids = torch.empty(0, dtype=torch.long)
        scanned = 0
        max_rows = 0

        for raw_cluster in clusters:
            cluster_id = int(raw_cluster)
            lo = int(self.index.offsets[cluster_id])
            hi = int(self.index.offsets[cluster_id + 1])
            cluster_scores = torch.empty(0, dtype=torch.float32)
            cluster_ids = torch.empty(0, dtype=torch.long)
            for start in range(lo, hi, self.index.block_size):
                end = min(start + self.index.block_size, hi)
                decoded = self.index._decode(self.index.code[start:end])
                scores = decoded @ query
                ids = self.index.ids[start:end].long()
                cluster_scores, cluster_ids = self.index._merge_topk(
                    cluster_scores, cluster_ids, scores, ids, top_k=effective_k,
                )
                scanned += end - start
                max_rows = max(max_rows, end - start)
            best_scores, best_ids = self.index._merge_topk(
                best_scores, best_ids, cluster_scores, cluster_ids, top_k=effective_k,
            )

        if best_scores.numel() == 0:
            raise RuntimeError("local traversal selected no populated clusters")
        return IVFSearchResult(
            indices=best_ids,
            scores=best_scores,
            stats=IVFSearchStats(
                probes=int(clusters.numel()),
                scanned=scanned,
                max_decode_rows=max_rows,
                certified=False,
            ),
        )

    def retrieve_evidence(
        self,
        query: Tensor,
        cursor: TraversalCursor | None = None,
        *,
        top_k: int = 2,
    ) -> TraversalEvidenceResult:
        """Route a query and map packed-index rows back to ANC evidence notes.

        The returned cursor is owned by the caller and should be retained per
        conversation. Raw evidence remains in ANCEvidenceBank and can be
        replayed with bank.replay_tokens(result.hits).
        """
        bank = self.index._bank
        if bank is None:
            raise RuntimeError("persistent evidence retrieval requires a bank-attached IVF index")
        if (
            bank._ivf_index is not self.index
            or bank._next_id != self.index._bank_version
        ):
            raise RuntimeError("evidence bank changed after IVF build; rebuild the index")
        from agi_ai.anc_evidence_bank import EvidenceHit

        routed = self.search(query, cursor, top_k=top_k)
        hits = tuple(
            EvidenceHit(
                note_id=bank._entries[int(row)]["note_id"],
                position=bank._entries[int(row)]["position"],
                score=float(score),
                priority=float(bank._entries[int(row)]["priority"]),
            )
            for row, score in zip(
                routed.search.indices, routed.search.scores, strict=True,
            )
        )
        return TraversalEvidenceResult(
            hits=hits,
            cursor=routed.cursor,
            stats=routed.stats,
        )

    def search(
        self,
        query: Tensor,
        cursor: TraversalCursor | None = None,
        *,
        top_k: int = 1,
    ) -> TraversalResult:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query = self._normalise_query(query, self.index.dimension)

        if float(torch.linalg.vector_norm(query)) <= 1e-12:
            result = self.index.search(query, top_k=top_k, nprobe=self.global_probes)
            cluster = int(self.index.valid[0])
            next_cursor = TraversalCursor(cluster, query.clone())
            return TraversalResult(
                result, next_cursor, TraversalStats(0, False, False),
            )

        if cursor is None:
            result, cluster_id = self._global_route(query, top_k)
            next_cursor = TraversalCursor(cluster_id, query.clone())
            return TraversalResult(
                result,
                next_cursor,
                TraversalStats(2 * self.index.occupied_clusters, True, False),
            )

        if cursor.cluster_id not in self._valid_set:
            raise ValueError("cursor cluster does not belong to this IVF index")
        previous_query = self._normalise_query(cursor.last_query, self.index.dimension)
        query_similarity = float(torch.dot(previous_query, query))
        if query_similarity < self.min_query_similarity:
            result, cluster_id = self._global_route(query, top_k)
            return TraversalResult(
                result,
                TraversalCursor(cluster_id, query.clone()),
                TraversalStats(2 * self.index.occupied_clusters, True, False),
            )

        local_clusters = torch.cat((
            torch.tensor([cursor.cluster_id], dtype=torch.long),
            self.neighbors[cursor.cluster_id],
        ))
        local_scores = self.index.centers[local_clusters] @ query
        order = torch.argsort(local_scores, descending=True, stable=True)
        best_position = int(order[0])
        best_score = float(local_scores[best_position])
        second_score = float(local_scores[order[1]]) if len(order) > 1 else -1.0
        margin = best_score - second_score

        if (
            best_score < self.min_local_similarity
            or margin < self.min_local_margin
        ):
            result, cluster_id = self._global_route(query, top_k)
            return TraversalResult(
                result,
                TraversalCursor(cluster_id, query.clone()),
                TraversalStats(2 * self.index.occupied_clusters, True, False),
            )

        selected = local_clusters[order[: self.local_probe_count]]
        result = self._local_search(query, selected, top_k)
        cluster_id = int(selected[0])
        return TraversalResult(
            result,
            TraversalCursor(cluster_id, query.clone()),
            TraversalStats(int(local_clusters.numel()), False, True),
        )

