from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from agi_ai.anc_evidence_ivf import ANCEvidenceIVFIndex
from agi_ai.anc_value_traversal import ANCTraversalCursor, ANCValueIndexedTraversal


def build_index(seed: int = 17) -> tuple[ANCEvidenceIVFIndex, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    prototypes = F.normalize(torch.randn(8, 16, generator=generator), dim=-1)
    labels = torch.randint(8, (2048,), generator=generator)
    keys = F.normalize(
        prototypes[labels] + 0.18 * torch.randn(2048, 16, generator=generator),
        dim=-1,
    )
    index = ANCEvidenceIVFIndex(
        keys, clusters=32, train_size=1024, block_size=31,
        build_block=256, seed=seed,
    )
    return index, prototypes


def test_first_query_anchors_globally_and_repeat_query_uses_local_route():
    index, prototypes = build_index()
    traversal = ANCValueIndexedTraversal(
        index, neighbor_count=8, local_cluster_count=3,
        drift_threshold=0.25, max_local_hops=4,
    )
    query = F.normalize(prototypes[2] + 0.03 * torch.ones(16), dim=0)
    first = traversal.search(query, top_k=3, global_nprobe=4)
    assert first.route == "global_initial"
    assert first.search.stats.probes == 4
    assert first.cursor.cluster_id in traversal.neighbors

    second = traversal.search(query, cursor=first.cursor, top_k=3, global_nprobe=4)
    assert second.route == "local"
    assert second.search.stats.probes == len(second.clusters)
    assert second.search.stats.probes <= 3
    assert not second.search.stats.certified
    assert second.cursor.local_hops == 1
    assert second.search.stats.max_decode_rows <= index.block_size


def test_abrupt_query_shift_forces_global_reanchor():
    index, prototypes = build_index(29)
    traversal = ANCValueIndexedTraversal(
        index, neighbor_count=4, local_cluster_count=3,
        drift_threshold=0.35, max_local_hops=6,
    )
    first_query = F.normalize(prototypes[0], dim=0)
    first = traversal.search(first_query)
    shifted_query = F.normalize(prototypes[1], dim=0)
    shifted = traversal.search(shifted_query, cursor=first.cursor)
    assert shifted.route in {"global_query_drift", "global_outside_neighborhood"}
    assert shifted.search.stats.probes == 4
    assert shifted.cursor.local_hops == 0


def test_local_hop_budget_forces_periodic_global_refresh():
    index, prototypes = build_index(31)
    traversal = ANCValueIndexedTraversal(
        index, neighbor_count=8, local_cluster_count=2,
        drift_threshold=0.1, max_local_hops=2,
    )
    query = F.normalize(prototypes[3], dim=0)
    result = traversal.search(query)
    result = traversal.search(query, cursor=result.cursor)
    assert result.route == "local"
    result = traversal.search(query, cursor=result.cursor)
    assert result.route == "local"
    result = traversal.search(query, cursor=result.cursor)
    assert result.route == "global_hop_limit"
    assert result.cursor.local_hops == 0


def test_feedback_is_delayed_bounded_and_only_updates_observed_edges():
    index, prototypes = build_index(43)
    traversal = ANCValueIndexedTraversal(index, utility_weight=0.1)
    query = F.normalize(prototypes[4], dim=0)
    first = traversal.search(query)
    same = traversal.search(query, cursor=first.cursor)
    assert same.transition_edge is None
    traversal.observe_feedback(same, 1.0)
    assert traversal.resident_bytes > index.n * 4

    source = first.cursor.cluster_id
    target = traversal.neighbors[source][0]
    before, count = traversal.edge_utility(source, target)
    assert before == 0.5 and count == 0
    # Delayed feedback updates only a real directed neighbourhood edge.
    edge_result = replace(same, transition_edge=(source, target))
    traversal.observe_feedback(edge_result, 1.0)
    after, count = traversal.edge_utility(source, target)
    assert after == pytest.approx(0.6)
    assert count == 1
    with pytest.raises(ValueError, match="reward"):
        traversal.observe_feedback(edge_result, 1.1)


def test_local_result_matches_exhaustive_search_over_its_selected_clusters():
    index, prototypes = build_index(47)
    traversal = ANCValueIndexedTraversal(
        index, neighbor_count=8, local_cluster_count=3, drift_threshold=0.1,
    )
    query = F.normalize(prototypes[5], dim=0)
    first = traversal.search(query)
    local = traversal.search(query, cursor=first.cursor, top_k=7)
    scores = []
    ids = []
    for cluster in local.clusters:
        lo, hi = int(index.offsets[cluster]), int(index.offsets[cluster + 1])
        decoded = index._decode(index.code[lo:hi])
        scores.append(decoded @ query)
        ids.append(index.ids[lo:hi].long())
    expected_scores = torch.cat(scores)
    expected_ids = torch.cat(ids)
    by_id = torch.argsort(expected_ids, stable=True)
    by_score = torch.argsort(expected_scores[by_id], descending=True, stable=True)
    expected = expected_ids[by_id[by_score[:7]]]
    assert local.search.indices.tolist() == expected.tolist()


def test_invalid_cursor_and_configuration_are_rejected():
    index, _ = build_index(53)
    with pytest.raises(ValueError, match="local_cluster_count"):
        ANCValueIndexedTraversal(index, neighbor_count=2, local_cluster_count=4)
    traversal = ANCValueIndexedTraversal(index)
    invalid = ANCTraversalCursor(-1, torch.ones(index.dimension))
    with pytest.raises(ValueError, match="cursor cluster"):
        traversal.search(torch.ones(index.dimension), cursor=invalid)
