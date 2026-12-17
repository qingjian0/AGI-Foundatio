"""Tests for static architecture generation and instantiated parameter auditing."""

import json

import pytest
import torch
from torch import nn

from agi_ai.architecture_search import (
    FAMILY_NAMES,
    audit_torch_model,
    build_candidate_manifest,
    estimate_trainable_parameters,
)


def test_generator_is_deterministic_and_emits_one_hundred_per_family() -> None:
    first = build_candidate_manifest()
    second = build_candidate_manifest()
    assert first == second
    assert first["candidate_count"] == 1000
    assert first["family_count"] == 10
    assert first["unique_configuration_count"] == 1000
    assert len({row["candidate_id"] for row in first["candidates"]}) == 1000
    assert {row["family"] for row in first["candidates"]} == set(FAMILY_NAMES)
    for summary in first["family_summaries"]:
        assert summary["selected"] == 100
        assert summary["unique_configurations"] == 100


def test_all_static_candidates_match_the_declared_parameter_window() -> None:
    manifest = build_candidate_manifest()
    lower = int(manifest["target_parameters"] * 0.98)
    upper = int(manifest["target_parameters"] * 1.02)
    for candidate in manifest["candidates"]:
        actual_estimate = estimate_trainable_parameters(candidate["config"])
        assert actual_estimate == candidate["estimated_trainable_parameters"]
        assert lower <= actual_estimate <= upper
        assert candidate["status"] == "static_candidate_not_trained"
        assert candidate["parameter_count_kind"] == (
            "analytical_template_estimate_not_instantiated"
        )


def test_gqa_parameter_formula_rejects_invalid_kv_head_count() -> None:
    config = {
        "family": "transformer_gqa_mqa",
        "hidden_size": 64,
        "n_layers": 2,
        "n_heads": 8,
        "kv_heads": 3,
        "ffn_hidden_size": 128,
        "vocab_size": 128,
    }
    with pytest.raises(ValueError, match="divisor"):
        estimate_trainable_parameters(config)


def test_instantiated_audit_counts_shared_tensor_once_and_reports_alias() -> None:
    class TiedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(16, 8)
            self.output = nn.Linear(8, 16, bias=False)
            self.output.weight = self.embedding.weight
            self.projection = nn.Linear(8, 4, bias=True)

    model = TiedModel()
    report = audit_torch_model(model, candidate_id="fixture-tied")
    expected = 16 * 8 + 8 * 4 + 4
    assert report["count_kind"] == "instantiated_unique_parameter_tensors"
    assert report["trainable_parameters"] == expected
    assert report["total_unique_parameters"] == expected
    assert report["unique_tensor_count"] == 3
    assert report["tied_parameter_aliases"] == [
        {"alias": "output.weight", "canonical_name": "embedding.weight"}
    ]


def test_instantiated_audit_separates_frozen_parameters() -> None:
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    model[0].weight.requires_grad_(False)
    report = audit_torch_model(model)
    assert report["frozen_parameters"] == 12
    assert report["trainable_parameters"] == 11
    assert report["total_unique_parameters"] == 23
