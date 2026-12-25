"""Persistent, feedback-aware local traversal over an ANC packed IVF index.

The IVF index remains the global anchor and correctness reference. A traversal
cursor reuses nearby centroid regions for correlated query streams, while a
drift/novelty guard forces global re-anchoring after topic changes or a bounded
number of local steps. Local results are exact within the visited clusters;
they are not certified globally.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from agi_ai.anc_evidence_ivf import IVFSearchResult, IVFSearchStats


@dataclass(frozen=True)
class ANCTraversalCursor:
    """Caller-owned state for one query stream."""

    cluster_id: int
    previous_query: Tensor
    local_hops: int = 0


@dataclass(frozen=True)
class ANCTraversalResult:
    """Retrieval result plus routing telemetry and next cursor."""

    search: IVFSearchResult
    cursor: ANCTraversalCursor
    route: str
    clusters: tuple[int, ...]
    query_similarity: float | None
    transition_edge: tuple[int, int] | None


class ANCValueIndexedTraversal:
    """Adaptive local traversal around persistent IVF address-space cursors.

    The static neighbourhood comes from centroid geometry. Optional delayed
    feedback learns a bounded EMA utility for directed cursor transitions; it
    can reorder local candidates but never changes the stored evidence or
    bypasses the global re-anchor path.
    """

    def __init__(
        self,
        index: Any,
        *,
        neighbor_count: int = 8,
        local_cluster_count: int = 3,
        drift_threshold: float = 0.35,
        max_local_hops: int = 8,
        utility_weight: float = 0.05,
        utility_ema: float = 0.20,
    ) -> None:
        if neighbor_count < 1 or local_cluster_count < 1:
            raise ValueError("neighbor_count and local_cluster_count must be positive")
        if local_cluster_count > neighbor_count + 1:
            raise ValueError("local_cluster_count cannot exceed neighbor_count + 1")
        if max_local_hops < 1:
            raise ValueError("max_local_hops must be positive")
        if not -1.0 <= drift_threshold <= 1.0:
            raise ValueError("drift_threshold must be in [-1, 1]")
        if utility_weight < 0 or not 0.0 < utility_ema <= 1.0:
            raise ValueError("utility_weight must be nonnegative and utility_ema in (0, 1]")
        self.index = index
        self.neighbor_count = int(neighbor_count)
        self.local_cluster_count = int(local_cluster_count)
        self.drift_threshold = float(drift_threshold)
        self.max_local_hops = int(max_local_hops)
        self.utility_weight = float(utility_weight)
        self.utility_ema = float(utility_ema)

        valid = index.valid.to(dtype=torch.long, device="cpu")
        if valid.numel() < 1:
            raise ValueError("IVF index must contain at least one populated cluster")
        valid_centers = index.centers[valid]
        similarities = valid_centers @ valid_centers.T
        similarities.fill_diagonal_(-torch.inf)
        k = min(self.neighbor_count, max(0, int(valid.numel()) - 1))
        neighbor_rows = torch.argsort(similarities, dim=1, descending=True, stable=True)[:, :k]
        valid_list = valid.tolist()
        self.neighbors: dict[int, tuple[int, ...]] = {
            int(cluster): tuple(int(valid[row]) for row in neighbor_rows[position])
            for position, cluster in enumerate(valid_list)
        }
        self._valid = set(self.neighbors)
        self._valid_position = {cluster: position for position, cluster in enumerate(valid_list)}

        # A compact O(N) reverse map is cheaper and more predictable than a
        # Python dictionary containing one object per archive row.
        self.row_to_cluster = torch.full((index.n,), -1, dtype=torch.int32)
        for cluster in valid.tolist():
            start = int(index.offsets[cluster])
            end = int(index.offsets[cluster + 1])
            self.row_to_cluster[index.ids[start:end].long()] = int(cluster)
        if bool((self.row_to_cluster < 0).any()):
            raise ValueError("IVF index row-to-cluster map is incomplete")

        # Directed-edge estimates start at an uninformative 0.5 prior.
        self._edge_utility: dict[tuple[int, int], float] = {}
        self._edge_observations: dict[tuple[int, int], int] = {}

    @property
    def resident_bytes(self) -> int:
        neighbor_values = sum(len(row) for row in self.neighbors.values())
        tensor_bytes = self.row_to_cluster.numel() * self.row_to_cluster.element_size()
        # Python dictionary payloads are reported separately as an estimate;
        # allocator/object overhead is measured by the benchmark's peak RSS.
        return tensor_bytes + neighbor_values * 4 + len(self._edge_utility) * 48

    def _normalize_query(self, query: Tensor) -> Tensor:
        if query.ndim != 1 or query.numel() != self.index.dimension:
            raise ValueError("query must be a vector matching the IVF dimension")
        query = query.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(query).all()):
            raise ValueError("query must contain only finite values")
        return F.normalize(query, dim=0)

    def _anchor(self, query: Tensor) -> tuple[int, Tensor]:
        valid = self.index.valid.long()
        scores = self.index.centers[valid] @ query
        position = int(torch.argmax(scores))
        return int(valid[position]), scores

    def _edge_mean(self, edge: tuple[int, int]) -> float:
        return self._edge_utility.get(edge, 0.5)

    def _local_clusters(
        self,
        cursor_cluster: int,
        anchor_cluster: int,
        center_scores: Tensor,
    ) -> tuple[int, ...]:
        candidates = [anchor_cluster]
        if cursor_cluster != anchor_cluster:
            candidates.append(cursor_cluster)
        ranked = sorted(
            self.neighbors[cursor_cluster],
            key=lambda cluster: -(
                float(center_scores[self._valid_position[cluster]])
                + self.utility_weight * (
                    self._edge_mean((cursor_cluster, cluster)) - 0.5
                )
            ),
        )
        for cluster in ranked:
            if cluster not in candidates:
                candidates.append(cluster)
            if len(candidates) >= self.local_cluster_count:
                break
        return tuple(candidates[: self.local_cluster_count])

    def _search_clusters(
        self, query: Tensor, clusters: tuple[int, ...], top_k: int,
    ) -> IVFSearchResult:
        best_scores = torch.empty(0, dtype=torch.float32)
        best_ids = torch.empty(0, dtype=torch.long)
        scanned = 0
        max_decode_rows = 0
        for cluster in clusters:
            lo = int(self.index.offsets[cluster])
            hi = int(self.index.offsets[cluster + 1])
            local_scores = torch.empty(0, dtype=torch.float32)
            local_ids = torch.empty(0, dtype=torch.long)
            for start in range(lo, hi, self.index.block_size):
                end = min(start + self.index.block_size, hi)
                decoded = self.index._decode(self.index.code[start:end])
                scores = decoded @ query
                ids = self.index.ids[start:end].long()
                local_scores, local_ids = self.index._merge_topk(
                    local_scores, local_ids, scores, ids, top_k=top_k,
                )
                scanned += end - start
                max_decode_rows = max(max_decode_rows, end - start)
            best_scores, best_ids = self.index._merge_topk(
                best_scores, best_ids, local_scores, local_ids, top_k=top_k,
            )
        if best_ids.numel() == 0:
            raise RuntimeError("local traversal visited no IVF rows")
        return IVFSearchResult(
            indices=best_ids,
            scores=best_scores,
            stats=IVFSearchStats(
                probes=len(clusters), scanned=scanned,
                max_decode_rows=max_decode_rows, certified=False,
            ),
        )

    def search(
        self,
        query: Tensor,
        *,
        cursor: ANCTraversalCursor | None = None,
        top_k: int = 1,
        global_nprobe: int = 4,
        adaptive_global: bool = False,
    ) -> ANCTraversalResult:
        if top_k < 1 or global_nprobe < 0:
            raise ValueError("top_k must be positive and global_nprobe nonnegative")
        q = self._normalize_query(query)
        anchor, center_scores = self._anchor(q)
        similarity: float | None = None
        transition: tuple[int, int] | None = None
        route = "global_initial"

        if cursor is not None:
            if cursor.cluster_id not in self._valid:
                raise ValueError("cursor cluster is not present in this IVF index")
            previous = self._normalize_query(cursor.previous_query)
            similarity = float(torch.dot(q, previous))
            reachable = {cursor.cluster_id, *self.neighbors[cursor.cluster_id]}
            if cursor.local_hops >= self.max_local_hops:
                route = "global_hop_limit"
            elif similarity < self.drift_threshold:
                route = "global_query_drift"
            elif anchor not in reachable:
                route = "global_outside_neighborhood"
            else:
                route = "local"
                if cursor.cluster_id != anchor:
                    transition = (cursor.cluster_id, anchor)

        if route == "local":
            clusters = self._local_clusters(cursor.cluster_id, anchor, center_scores)
            result = self._search_clusters(q, clusters, top_k)
            next_hops = cursor.local_hops + 1
        else:
            result = self.index.search(
                q, top_k=top_k, nprobe=global_nprobe, adaptive=adaptive_global,
            )
            # The wrapped IVF API does not expose its probed cluster IDs. Keep
            # this field empty rather than misreporting the nearest centroid as
            # the complete set of clusters scanned by a global route.
            clusters = ()
            next_hops = 0

        next_cursor = ANCTraversalCursor(
            cluster_id=anchor,
            previous_query=q.clone(),
            local_hops=next_hops,
        )
        return ANCTraversalResult(
            search=result,
            cursor=next_cursor,
            route=route,
            clusters=clusters,
            query_similarity=similarity,
            transition_edge=transition,
        )

    def observe_feedback(self, result: ANCTraversalResult, reward: float) -> None:
        """Update one transition's utility after downstream feedback arrives."""
        if not 0.0 <= reward <= 1.0:
            raise ValueError("reward must be in [0, 1]")
        edge = result.transition_edge
        if edge is None:
            return
        if edge[0] not in self._valid or edge[1] not in self.neighbors[edge[0]]:
            raise ValueError("feedback transition is not a valid local graph edge")
        prior = self._edge_mean(edge)
        self._edge_utility[edge] = prior + self.utility_ema * (float(reward) - prior)
        self._edge_observations[edge] = self._edge_observations.get(edge, 0) + 1

    def edge_utility(self, source_cluster: int, target_cluster: int) -> tuple[float, int]:
        edge = (source_cluster, target_cluster)
        return self._edge_mean(edge), self._edge_observations.get(edge, 0)
