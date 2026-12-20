from __future__ import annotations

import torch
import torch.nn.functional as F

from agi_ai.anc_evidence_ivf import ANCEvidenceIVFIndex
from agi_ai.anc_persistent_traversal import ANCPersistentTraversal, TraversalCursor


def _unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def _index(seed: int = 17) -> tuple[ANCEvidenceIVFIndex, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    prototypes = _unit(torch.randn(64, 16, generator=g))
    labels = torch.randint(64, (4096,), generator=g)
    keys = _unit(prototypes[labels] + 0.18 * _unit(torch.randn(4096, 16, generator=g)))
    index = ANCEvidenceIVFIndex(
        keys, clusters=64, train_size=2048, block_size=32, build_block=256, seed=seed,
    )
    return index, keys


def _note_in_cluster(index: ANCEvidenceIVFIndex, cluster: int) -> int:
    lo = int(index.offsets[cluster])
    hi = int(index.offsets[cluster + 1])
    assert hi > lo
    return int(index.ids[lo])


def test_graph_contains_only_valid_nonself_clusters():
    index, _ = _index()
    router = ANCPersistentTraversal(index, degree=8)
    for cluster, neighbors in router.neighbors.items():
        assert cluster in set(index.valid.tolist())
        assert len(neighbors) == 8
        assert cluster not in neighbors.tolist()
        assert set(neighbors.tolist()).issubset(set(index.valid.tolist()))


def test_correlated_query_moves_within_local_neighborhood():
    index, keys = _index(23)
    router = ANCPersistentTraversal(
        index,
        degree=12,
        min_query_similarity=0.0,
        min_local_similarity=-1.0,
        min_local_margin=0.0,
    )
    start = int(index.valid[3])
    neighbor = int(router.neighbors[start][0])
    note_id = _note_in_cluster(index, neighbor)
    query = keys[note_id]

    cursor = TraversalCursor(start, index.centers[start].clone())
    result = router.search(query, cursor, top_k=1)
    assert result.stats.local
    assert not result.stats.reanchored
    assert result.search.indices.tolist() == [note_id]
    assert result.cursor.cluster_id == neighbor


def test_abrupt_shift_reanchors_through_global_ivf():
    index, keys = _index(29)
    router = ANCPersistentTraversal(index, degree=8, min_query_similarity=0.95)
    current = int(index.valid[0])
    far = int(index.valid[-1])
    note_id = _note_in_cluster(index, far)
    query = keys[note_id]
    cursor = TraversalCursor(current, index.centers[current].clone())

    result = router.search(query, cursor, top_k=1)
    baseline = index.search(query, top_k=1, nprobe=router.global_probes)
    assert result.stats.reanchored
    assert not result.stats.local
    assert result.stats.center_evaluations == 2 * index.occupied_clusters
    assert result.search.indices.tolist() == baseline.indices.tolist()


def test_initial_query_uses_global_anchor_and_returns_cursor():
    index, keys = _index(31)
    router = ANCPersistentTraversal(index)
    note_id = 17
    result = router.search(keys[note_id], top_k=1)
    baseline = index.search(keys[note_id], top_k=1, nprobe=router.global_probes)
    assert result.stats.reanchored
    assert result.stats.center_evaluations == 2 * index.occupied_clusters
    assert result.cursor.cluster_id in set(index.valid.tolist())
    assert result.search.indices.tolist() == baseline.indices.tolist()
