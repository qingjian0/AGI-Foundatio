from __future__ import annotations

import copy

import pytest

from scripts.build_dynamic_mixture_schedule import build_dynamic_schedule


CATEGORIES = {
    "zh-general": 0.32,
    "en-general": 0.18,
    "math-logic": 0.10,
    "code": 0.12,
    "science-tech": 0.10,
    "books-encyclopedia": 0.08,
    "education-tutorials": 0.05,
    "other-languages": 0.05,
}
GATES = {
    "source_rights_verified": True,
    "privacy_review_complete": True,
    "human_quality_review_complete": True,
    "deduplication_complete": True,
    "benchmark_contamination_review_complete": True,
    "split_isolation_verified": True,
}


def payload() -> dict:
    return {
        "corpus_snapshot_id": "corpus-test-001",
        "proxy_experiment_id": "proxy-test-001",
        "seed_count": 3,
        "tokens_per_window": 1000,
        "baseline_shares": copy.deepcopy(CATEGORIES),
        "release_gates": copy.deepcopy(GATES),
        "windows": [
            {"validation_loss_by_seed": {
                f"seed-{seed}": {name: 2.0 for name in CATEGORIES}
                for seed in range(3)
            }},
            {"validation_loss_by_seed": {
                f"seed-{seed}": {
                    **{name: 2.0 for name in CATEGORIES},
                    "zh-general": 4.0,
                    "science-tech": 3.0,
                }
                for seed in range(3)
            }},
        ],
    }


def test_dynamic_schedule_is_deterministic_and_conserves_budget() -> None:
    first = build_dynamic_schedule(payload())
    second = build_dynamic_schedule(payload())
    assert first == second
    assert first["target_training_tokens"] == 2000
    assert len(first["windows"]) == 2
    assert all(window["sum_token_quotas"] == 1000 for window in first["windows"])
    assert all(window["sum_sampling_shares"] == pytest.approx(1.0) for window in first["windows"])


def test_dynamic_schedule_respects_baseline_relative_bounds() -> None:
    result = build_dynamic_schedule(payload())
    for window in result["windows"]:
        for category, baseline in CATEGORIES.items():
            share = window["sampling_shares"][category]
            assert share >= baseline * 0.75 - 1e-12
            assert share <= baseline * 1.25 + 1e-12


def test_dynamic_schedule_changes_weights_in_response_to_loss() -> None:
    result = build_dynamic_schedule(payload())
    baseline = result["baseline_shares"]
    second = result["windows"][1]["sampling_shares"]
    assert second["zh-general"] > baseline["zh-general"]
    assert second["science-tech"] > baseline["science-tech"]


def test_dynamic_schedule_rejects_unresolved_release_gate() -> None:
    data = payload()
    data["release_gates"]["human_quality_review_complete"] = False
    with pytest.raises(ValueError, match="unresolved release gates"):
        build_dynamic_schedule(data)


def test_dynamic_schedule_rejects_missing_domain_loss() -> None:
    data = payload()
    del data["windows"][0]["validation_loss_by_seed"]["seed-0"]["code"]
    with pytest.raises(ValueError, match="exactly"):
        build_dynamic_schedule(data)


def test_dynamic_schedule_rejects_non_positive_or_non_finite_loss() -> None:
    data = payload()
    data["windows"][0]["validation_loss_by_seed"]["seed-0"]["code"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        build_dynamic_schedule(data)


def test_dynamic_schedule_requires_three_seed_proxy_evidence() -> None:
    data = payload()
    data["seed_count"] = 2
    with pytest.raises(ValueError, match="at least 3"):
        build_dynamic_schedule(data)


def test_dynamic_schedule_requires_immutable_provenance_ids() -> None:
    data = payload()
    data["corpus_snapshot_id"] = ""
    with pytest.raises(ValueError, match="immutable identifier"):
        build_dynamic_schedule(data)


def test_dynamic_schedule_requires_actual_per_seed_loss_trajectories() -> None:
    data = payload()
    del data["windows"][0]["validation_loss_by_seed"]["seed-2"]
    with pytest.raises(ValueError, match="exactly 3 distinct seed entries"):
        build_dynamic_schedule(data)


def test_dynamic_schedule_aggregates_seed_losses_geometrically() -> None:
    data = payload()
    data["windows"][0]["validation_loss_by_seed"]["seed-0"]["zh-general"] = 1.0
    data["windows"][0]["validation_loss_by_seed"]["seed-1"]["zh-general"] = 4.0
    data["windows"][0]["validation_loss_by_seed"]["seed-2"]["zh-general"] = 16.0
    result = build_dynamic_schedule(data)
    assert result["windows"][0]["validation_loss"]["zh-general"] == pytest.approx(4.0)
    assert len(result["windows"][0]["validation_loss_by_seed"]) == 3



def test_dynamic_schedule_requires_same_seed_ids_across_windows() -> None:
    data = payload()
    data["windows"][1]["validation_loss_by_seed"]["seed-2"] = (
        data["windows"][1]["validation_loss_by_seed"].pop("seed-3")
        if "seed-3" in data["windows"][1]["validation_loss_by_seed"]
        else {name: 2.0 for name in CATEGORIES}
    )
    with pytest.raises(ValueError, match="same seed IDs"):
        build_dynamic_schedule(data)
