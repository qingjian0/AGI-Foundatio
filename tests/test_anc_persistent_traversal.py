from __future__ import annotations

import pytest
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



def test_traversal_maps_hits_to_raw_anc_evidence_and_replays_tokens():
    from agi_ai.anc_evidence_bank import ANCEvidenceBank

    torch.manual_seed(53)
    keys = _unit(torch.randn(96, 16))
    bank = ANCEvidenceBank(capacity=96, max_note_tokens=4)
    for index, key in enumerate(keys):
        token_ids = torch.tensor([index // 256, index % 256], dtype=torch.long)
        bank.write(token_ids, key, key, torch.zeros_like(key), position=index * 2)
    index = bank.build_ivf_index(clusters=12, train_size=96, block_size=13, seed=53)
    router = ANCPersistentTraversal(index, degree=4, local_probe_count=1)
    query_note = 41
    result = router.retrieve_evidence(keys[query_note], top_k=1)
    assert len(result.hits) == 1
    hit = result.hits[0]
    assert hit.note_id == query_note
    assert hit.position == query_note * 2
    replay = bank.replay_tokens(result.hits, separator_byte=None)
    assert replay.tolist() == [0, query_note]


def test_traversal_rejects_stale_bank_index_after_write():
    from agi_ai.anc_evidence_bank import ANCEvidenceBank

    torch.manual_seed(59)
    keys = _unit(torch.randn(24, 16))
    bank = ANCEvidenceBank(capacity=32, max_note_tokens=4)
    for index, key in enumerate(keys):
        bank.write(
            torch.tensor([index, 255 - index], dtype=torch.long),
            key, key, torch.zeros_like(key), position=index,
        )
    index = bank.build_ivf_index(clusters=6, train_size=24, seed=59)
    router = ANCPersistentTraversal(index, degree=3)
    bank.write(
        torch.tensor([250, 251], dtype=torch.long),
        torch.ones(16), torch.ones(16) * 10, torch.zeros(16), position=99,
    )
    with pytest.raises(RuntimeError, match="bank changed after IVF build"):
        router.retrieve_evidence(torch.ones(16))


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
