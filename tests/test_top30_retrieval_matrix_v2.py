"""Tests for V2 calibration metrics and one-step training runner."""
from __future__ import annotations

from scripts.run_top30_retrieval_matrix_v2 import (
    _average_precision,
    _classification_metrics,
    _roc_auc,
    _select_threshold,
)


def test_auc_and_average_precision_for_perfect_ranking() -> None:
    labels = [0, 0, 1, 1]
    scores = [-2.0, -1.0, 1.0, 2.0]
    assert _roc_auc(labels, scores) == 1.0
    assert _average_precision(labels, scores) == 1.0


def test_auc_and_average_precision_handle_ties() -> None:
    assert _roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert _average_precision([0, 1], [0.5, 0.5]) == 0.5


def test_answerable_and_unknown_error_rates_are_separate() -> None:
    result = _classification_metrics([1, 1, 0, 0], [2.0, -1.0, 1.0, -2.0], 0.0)
    assert result["true_answerable"] == 1
    assert result["true_unknown"] == 1
    assert result["false_accept"] == 1
    assert result["false_unknown"] == 1
    assert result["false_accept_rate"] == 0.5
    assert result["false_unknown_rate"] == 0.5
    assert result["balanced_accuracy"] == 0.5


def test_threshold_uses_validation_balanced_accuracy() -> None:
    labels, scores = [1, 1, 0, 0], [2.0, 1.0, -1.0, -2.0]
    selected = _select_threshold(labels, scores)
    measured = _classification_metrics(labels, scores, selected["threshold"])
    assert measured["balanced_accuracy"] == 1.0
    assert selected["validation_balanced_accuracy"] == 1.0


def test_hie005_one_step_candidate_smoke() -> None:
    from scripts.run_top30_retrieval_matrix_v2 import run_candidate

    result = run_candidate(
        candidate_id="HIE-005",
        catalog="v1",
        seeds=(17,),
        steps=1,
        batch_size=4,
        examples_per_fact_count=1,
    )
    assert result["status"] == "COMPLETED"
    assert result["actual_parameter_count"] == result["compiled_parameter_count"]
    assert set(result["aggregate"]) == {
        "assignment_ood", "key_id_ood", "key_prefix_ood",
        "unseen_value_ood", "format_ood",
    }
    run = result["runs"][0]
    assert set(run["untrained_random_model_baseline"]) == {
        "assignment_ood", "key_id_ood", "key_prefix_ood",
        "unseen_value_ood", "format_ood",
    }
    assert run["threshold_selection"]["threshold_source"] == "mixed_validation_only"
    assert run["runtime_fingerprint"]["deterministic_algorithms"] is True
    assert run["runtime_fingerprint"]["torch"]
    repro = run["reproducibility"]
    for key in ("initial_model_state_sha256", "sampler_trace_sha256", "loss_trace_sha256", "final_model_state_sha256", "training_trace_sha256"):
        assert len(repro[key]) == 64
    for key in ("validation_scores_sha256", "threshold_selection_sha256"):
        assert len(repro[key]) == 64
    for key in ("evaluation_prediction_sha256", "evaluation_metrics_sha256"):
        assert set(repro[key]) == {
            "assignment_ood", "key_id_ood", "key_prefix_ood",
            "unseen_value_ood", "format_ood",
        }
        assert all(len(value) == 64 for value in repro[key].values())
    assert repro["sampled_steps"] == 1
    assert repro["sampled_presentations"] == 4
    for split in result["aggregate"]:
        metrics = run["evaluation"][split]["metrics"]
        assert metrics["examples"] == 12
        assert metrics["false_accept_rate"] is not None
        assert metrics["false_unknown_rate"] is not None


def test_batched_generation_and_target_nll_match_single_example_paths() -> None:
    import math

    import torch

    from agi_ai.architecture_modules import instantiate_candidate
    from scripts.run_top30_retrieval_matrix_v2 import (
        _catalog,
        _generate_and_score,
        _generate_and_score_batch,
        _target_nll,
        _target_nll_batch,
    )
    from scripts.top30_retrieval_dataset_v2 import build_suite

    suite = build_suite(seed=17, examples_per_fact_count=1)
    examples = suite["assignment_ood"][:2] + suite["assignment_ood"][-2:]
    device = torch.device("cpu")

    # Exercise one representative from each mechanism family retained in Top-30.
    for candidate_id in ("HIE-005", "EPI-005", "TRA-010"):
        item = next(row for row in _catalog("v1") if row["candidate_id"] == candidate_id)
        torch.manual_seed(123)
        model = instantiate_candidate(item).to(device)
        model.context_length = 512
        model.eval()

        singles = [
            _generate_and_score(model, row.prompt, device, max_new_bytes=8)
            for row in examples
        ]
        batched = _generate_and_score_batch(
            model, [row.prompt for row in examples], device, max_new_bytes=8
        )
        for expected, actual in zip(singles, batched, strict=True):
            assert expected[0] == actual[0]
            assert expected[2] == actual[2]
            assert math.isclose(expected[1], actual[1], rel_tol=1e-6, abs_tol=1e-6)

        single_nll = [_target_nll(model, row, device) for row in examples]
        batch_nll = _target_nll_batch(model, examples, device)
        for expected, actual in zip(single_nll, batch_nll, strict=True):
            assert math.isclose(expected, actual, rel_tol=1e-5, abs_tol=1e-5)


def test_model_state_digest_is_stable_and_sensitive_to_weights() -> None:
    import torch
    from torch import nn

    from scripts.run_top30_retrieval_matrix_v2 import _model_state_sha256
    torch.manual_seed(19)
    model = nn.Linear(4, 3)
    first = _model_state_sha256(model)
    assert first == _model_state_sha256(model)
    with torch.no_grad():
        model.weight[0, 0].add_(1.0)
    assert first != _model_state_sha256(model)


def test_deterministic_algorithms_are_enabled() -> None:
    import torch

    from scripts.run_top30_retrieval_matrix_v2 import _configure_determinism
    _configure_determinism()
    assert torch.are_deterministic_algorithms_enabled()


def test_json_sha256_is_canonical_and_order_sensitive_for_lists() -> None:
    from scripts.run_top30_retrieval_matrix_v2 import _json_sha256

    assert _json_sha256({"b": 2, "a": 1}) == _json_sha256({"a": 1, "b": 2})
    assert _json_sha256([1, 2]) != _json_sha256([2, 1])


def test_same_seed_replay_matches_all_training_stage_digests() -> None:
    from scripts.run_top30_retrieval_matrix_v2 import run_candidate

    kwargs = {
        "candidate_id": "HIE-005",
        "catalog": "v1",
        "seeds": (17,),
        "steps": 2,
        "batch_size": 4,
        "examples_per_fact_count": 1,
        "device_name": "cpu",
        "max_new_bytes": 4,
    }
    first = run_candidate(**kwargs)["runs"][0]
    second = run_candidate(**kwargs)["runs"][0]

    assert first["manifest_sha256"] == second["manifest_sha256"]
    assert first["runtime_fingerprint"] == second["runtime_fingerprint"]
    assert first["reproducibility"] == second["reproducibility"]
    assert first["threshold_selection"] == second["threshold_selection"]
    from scripts.run_top30_retrieval_matrix_v2 import _json_sha256

    for split in ("assignment_ood", "key_id_ood", "key_prefix_ood", "unseen_value_ood", "format_ood"):
        assert first["evaluation"][split]["metrics"] == second["evaluation"][split]["metrics"]
        assert first["reproducibility"]["evaluation_prediction_sha256"][split] == _json_sha256(
            first["evaluation"][split]["predictions"]
        )
        assert first["reproducibility"]["evaluation_metrics_sha256"][split] == _json_sha256(
            first["evaluation"][split]["metrics"]
        )

    threshold_selection = {
        "threshold": first["threshold_selection"]["threshold"],
        "validation_balanced_accuracy": first["threshold_selection"]["validation_balanced_accuracy"],
    }
    assert first["reproducibility"]["threshold_selection_sha256"] == _json_sha256({
        "validation_scores_sha256": first["reproducibility"]["validation_scores_sha256"],
        "selected_threshold": threshold_selection,
        "validation_metrics": first["threshold_selection"]["validation_metrics"],
    })
