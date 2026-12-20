from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F

from agi_ai.anc_evidence_bank import ANCEvidenceBank, answer_with_evidence, build_anc_evidence_bank
from agi_ai.anc_evidence_ivf import ANCEvidenceIVFIndex
from agi_ai.anc_omega import ANCOmegaModel
from scripts import train_agi_100m_linear_attention as trainer

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"


def _small_bank(keys: torch.Tensor) -> ANCEvidenceBank:
    bank = ANCEvidenceBank(capacity=len(keys), max_note_tokens=4)
    for index, key in enumerate(keys):
        tokens = torch.tensor([index // 256, index % 256], dtype=torch.long)
        bank.write(tokens, key, key, torch.zeros_like(key), position=index * 3)
    return bank


def test_int4_index_full_probe_parity_and_bounded_decode():
    torch.manual_seed(21)
    keys = F.normalize(torch.randn(513, 16), dim=-1)
    bank = _small_bank(keys)
    index = bank.build_ivf_index(
        clusters=32, train_size=256, block_size=23, build_block=64, seed=9,
    )
    assert all(row["semantic"] is None for row in bank._entries)
    assert all(row["dynamic"] is None for row in bank._entries)
    query = keys[117] + 0.08 * torch.randn(16)
    decoded = index.materialize_keys()
    expected_scores = decoded @ F.normalize(query, dim=0)
    expected = torch.argsort(expected_scores, descending=True, stable=True)[:5]
    full = index.search(query, top_k=5, nprobe=0)
    assert full.indices.tolist() == expected.tolist()
    assert full.stats.scanned == len(keys)
    assert full.stats.max_decode_rows <= 23
    assert full.stats.certified
    hits = bank.retrieve(
        query, keys[117], torch.zeros(16), top_k=5, ivf_nprobe=0,
    )
    assert [hit.note_id for hit in hits] == expected.tolist()


def test_certified_adaptive_probe_is_exact_against_packed_full_scan():
    torch.manual_seed(29)
    prototypes = F.normalize(torch.randn(64, 16), dim=-1)
    labels = torch.randint(64, (4096,))
    keys = F.normalize(prototypes[labels] + 0.22 * torch.randn(4096, 16), dim=-1)
    bank = _small_bank(keys)
    index = bank.build_ivf_index(
        clusters=64, train_size=2048, block_size=64, seed=4,
    )
    queries = F.normalize(keys[:32] + 0.1 * torch.randn(32, 16), dim=-1)
    total_probes = []
    for query in queries:
        expected = index.search(query, top_k=3, nprobe=0)
        adaptive = index.search(query, top_k=3, nprobe=2, adaptive=True)
        assert adaptive.indices.tolist() == expected.indices.tolist()
        assert adaptive.stats.certified
        assert 1 <= adaptive.stats.probes <= index.occupied_clusters
        total_probes.append(adaptive.stats.probes)
    assert max(total_probes) <= index.occupied_clusters


def test_streaming_topk_ties_and_large_list_block_bound():
    keys = F.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(257, 1), dim=-1)
    index = ANCEvidenceIVFIndex(
        keys, clusters=4, train_size=64, block_size=7, build_block=32, seed=11,
    )
    result = index.search(torch.tensor([1.0, 0.0, 0.0, 0.0]), top_k=5, nprobe=0)
    assert result.indices.tolist() == [0, 1, 2, 3, 4]
    assert result.stats.scanned == 257
    assert result.stats.max_decode_rows <= 7
    adaptive = index.search(
        torch.tensor([1.0, 0.0, 0.0, 0.0]),
        top_k=5, nprobe=1, adaptive=True,
    )
    assert adaptive.indices.tolist() == [0, 1, 2, 3, 4]
    assert adaptive.stats.certified
    assert adaptive.stats.max_decode_rows <= 7


def test_zero_query_returns_deterministic_smallest_ids_without_scan():
    keys = F.normalize(torch.randn(257, 16), dim=-1)
    bank = _small_bank(keys)
    index = bank.build_ivf_index(clusters=32, train_size=128, block_size=11)
    result = index.search(torch.zeros(16), top_k=7, nprobe=4, adaptive=True)
    assert result.indices.tolist() == list(range(7))
    assert result.scores.tolist() == [0.0] * 7
    assert result.stats.probes == 0
    assert result.stats.scanned == 0
    assert result.stats.max_decode_rows == 0
    assert result.stats.certified


def test_index_compression_staleness_and_write_rebuild():
    torch.manual_seed(37)
    keys = F.normalize(torch.randn(96, 16), dim=-1)
    bank = _small_bank(keys)
    uncompressed_bytes = bank.estimated_storage_bytes
    index = bank.build_ivf_index(clusters=12, train_size=96, compress=True)
    compressed_bytes = bank.estimated_storage_bytes
    assert compressed_bytes < uncompressed_bytes
    accepted = bank.write(
        torch.tensor([250, 251]), torch.ones(16), torch.ones(16) * 100,
        torch.zeros(16), position=999,
    )
    assert accepted
    with pytest.raises(RuntimeError, match="changed after IVF build"):
        index.retrieve(torch.ones(16), top_k=1)
    assert bank._ivf_index is None
    assert all(row["semantic"] is not None for row in bank._entries)
    assert bank.write(
        torch.tensor([252, 253]), torch.ones(16), torch.ones(16) * 100,
        torch.zeros(16), position=1002,
    )
    assert len(bank) == 96
    rebuilt = bank.build_ivf_index(clusters=12, train_size=96, seed=37)
    assert rebuilt.n == len(bank)


def test_archive_roundtrip_materializes_compressed_semantic_keys():
    torch.manual_seed(41)
    keys = F.normalize(torch.randn(64, 16), dim=-1)
    bank = _small_bank(keys)
    bank.build_ivf_index(clusters=8, train_size=64, seed=2)
    restored = ANCEvidenceBank.from_dict(bank.to_dict())
    assert len(restored) == len(bank)
    assert restored._ivf_index is None
    assert all(row["semantic"] is not None for row in restored._entries)
    for left, right in zip(bank.to_dict()["entries"], restored.to_dict()["entries"], strict=True):
        torch.testing.assert_close(
            torch.tensor(left["semantic"]), torch.tensor(right["semantic"]),
            rtol=1e-6, atol=1e-6,
        )


def test_native_model_replay_uses_compressed_ivf_index(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(73)
    manifest, _ = trainer.load_model_candidate(MANIFEST)
    manifest["architecture"].update(
        hidden_width=16, group_dim=4, feed_forward_width=32,
        layer_count=2, context_length=64,
    )
    manifest["target_trainable_parameters"] = 7_552
    manifest["parameter_accounting"]["formula_trainable_parameters"] = 7_552
    path = tmp_path / "anc-ivf-tiny.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    model = ANCOmegaModel(
        trainer.load_model_candidate(path)[1], activation_checkpoint_chunk_size=4,
    ).eval()
    context = torch.tensor(
        [list(b"alpha is seven\nbeta is nine\ngamma is five")], dtype=torch.long,
    )
    bank, _ = build_anc_evidence_bank(model, context, note_length=12, capacity=4)
    bank.build_ivf_index(clusters=4, train_size=4, block_size=2, seed=5)
    assert bank._ivf_index is not None
    assert all(row["semantic"] is None for row in bank._entries)
    query = torch.tensor([list(b"what is alpha?")], dtype=torch.long)
    answer = answer_with_evidence(
        model, bank, query, base_state=model.initial_state(1), top_k=2,
    )
    assert answer.logits.shape == (1, query.shape[1], 256)
    assert torch.isfinite(answer.logits).all()
    assert answer.replay_tokens.numel() > 0
