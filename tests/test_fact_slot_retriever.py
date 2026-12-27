"""Tests for the shared Top-30 fact-slot retrieval and pointer copy primitives."""
from __future__ import annotations

import pytest
import torch

from agi_ai.fact_slot_retriever import FactSlotRetriever, copy_value_span


def test_fact_slot_parameter_inventory_is_exact() -> None:
    model = FactSlotRetriever(embedding_dim=32, hidden_dim=32)
    assert model.trainable_parameter_count() == 21058


def test_shared_encoder_scores_batch_with_padded_fact_slots() -> None:
    model = FactSlotRetriever()
    logits, route_logits, raw_scores = model(
        query_keys=["K-002", "東京"],
        fact_keys=[
            ["K-001", "K-002", "K-003"],
            ["K-004", "東京"],
        ],
    )
    assert logits.shape == (2, 3)
    assert raw_scores.shape == (2, 3)
    assert route_logits.shape == (2,)
    assert torch.isfinite(logits).all()
    assert raw_scores[1, 2].item() < -1000


def test_encoder_requires_nonempty_fact_keys() -> None:
    model = FactSlotRetriever()
    with pytest.raises(ValueError, match="at least one fact key"):
        model(query_keys=["K-1"], fact_keys=[[]])


def test_pointer_copy_uses_selected_slot_not_value_search() -> None:
    source = "K1=same;K2=same;K3=東京".encode("utf-8")
    first = source.index(b"same")
    second = source.index(b"same", first + 1)
    unicode_start = source.index("東京".encode("utf-8"))
    spans = [
        (first, first + len(b"same")),
        (second, second + len(b"same")),
        (unicode_start, unicode_start + len("東京".encode("utf-8"))),
    ]
    assert copy_value_span(source, spans, 1) == b"same"
    assert copy_value_span(source, spans, 2) == "東京".encode("utf-8")
    assert copy_value_span(source, spans, -1) is None


def test_pointer_copy_rejects_bad_indices_and_spans() -> None:
    with pytest.raises(IndexError):
        copy_value_span(b"K=V", [(2, 3)], 1)
    with pytest.raises(ValueError, match="invalid"):
        copy_value_span(b"K=V", [(3, 9)], 0)
