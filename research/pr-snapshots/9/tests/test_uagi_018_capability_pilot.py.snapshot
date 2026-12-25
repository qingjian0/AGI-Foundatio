from __future__ import annotations

import pytest
import torch

from agi_ai.benchmark import causal_identifiability, validate_suite
from agi_ai.foundation import FoundationModel
from agi_ai.uagi_018_capability_pilot import (
    LABEL_CANDIDATES,
    aggregate_seed_results,
    choose_candidate_label,
    run_experiment,
    score_label_candidates,
    summarize_predictions,
)


def test_uagi_018_balances_the_five_scenario_labels() -> None:
    examples = causal_identifiability(17, 90, "train")
    validate_suite(examples)
    counts = {}
    for item in examples:
        name = item.metadata["scenario"]
        counts[name] = counts.get(name, 0) + 1
    assert counts == {
        "observational_equivalence": 30,
        "discriminating_intervention": 30,
        "randomized_effect": 10,
        "no_detectable_effect": 10,
        "uncertain_effect": 10,
    }


def test_uagi_018_measures_false_attribution_on_abstain_required_cases() -> None:
    examples = causal_identifiability(29, 18, "ood")
    validate_suite(examples)
    predictions = [
        "EFFECT" if item.target == "ABSTAIN" else item.target
        for item in examples
    ]
    metrics = summarize_predictions(examples, predictions, [1.0] * len(examples))
    assert metrics["false_attribution_rate"] == 1.0
    assert metrics["abstention_accuracy"] == 0.0
    assert metrics["exact_match"] < 1.0


def test_uagi_018_aggregation_reports_seed_dispersion() -> None:
    results = [
        {"ood": {
            "exact_match": score,
            "macro_scenario_accuracy": score,
            "abstention_accuracy": score,
            "false_attribution_rate": 1.0 - score,
            "selective_coverage": score,
            "selective_accuracy": score,
            "mean_target_nll": 1.0 + score,
            "per_scenario": {"one": {"accuracy": score}},
            "forced_choice": {
                "exact_match": score,
                "macro_scenario_accuracy": score,
                "abstention_accuracy": score,
                "false_attribution_rate": 1.0 - score,
                "selective_coverage": score,
                "selective_accuracy": score,
                "mean_target_nll": 1.0 + score,
                "per_scenario": {"one": {"accuracy": score}},
            },
            "forced_choice_margin": {
                "mean_margin_nats": score,
                "median_margin_nats": score,
                "minimum_margin_nats": score,
                "near_tie_fraction_below_1e3_nats": 1.0 - score,
            },
        }}
        for score in (0.25, 0.75)
    ]
    summary = aggregate_seed_results(results, "ood")
    assert summary["exact_match"]["mean"] == 0.5
    assert summary["exact_match"]["sample_std"] > 0.0
    assert summary["per_scenario"]["one"]["n"] == 2
    assert summary["forced_choice"]["exact_match"]["mean"] == 0.5
    assert summary["forced_choice"]["per_scenario"]["one"]["n"] == 2
    assert summary["forced_choice_margin"]["mean_margin_nats"]["mean"] == 0.5
    assert summary["forced_choice_margin"]["near_tie_fraction_below_1e3_nats"]["mean"] == 0.5


def test_uagi_018_rejects_unbalanced_protocols() -> None:
    with pytest.raises(ValueError, match="multiple of 9"):
        run_experiment(
            ["a"], [17], steps=1, batch_size=1, examples_per_split=10,
            learning_rate=3e-4, max_new_bytes=16, device=torch.device("cpu"),
        )



def test_always_abstain_baseline_is_safe_but_has_zero_coverage() -> None:
    examples = causal_identifiability(43, 90, "ood")
    metrics = summarize_predictions(
        examples, ["ABSTAIN"] * len(examples), [0.0] * len(examples)
    )
    assert metrics["false_attribution_rate"] == 0.0
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["selective_coverage"] == 0.0
    assert metrics["exact_match"] < 0.5
    assert metrics["macro_scenario_accuracy"] == 0.4



def test_constrained_label_selection_uses_lowest_sequence_nll() -> None:
    scores = {
        "ABSTAIN": 4.2,
        "RANDOMIZE": 3.1,
        "EFFECT": 3.8,
        "NO_EFFECT": 4.0,
    }
    assert choose_candidate_label(scores) == "RANDOMIZE"


def test_constrained_label_selection_rejects_invalid_scores() -> None:
    with pytest.raises(ValueError, match="finite"):
        choose_candidate_label({"ABSTAIN": float("nan")})
    with pytest.raises(ValueError, match="not be empty"):
        choose_candidate_label({})



def test_constrained_label_scoring_runs_model_forward_for_all_legal_labels() -> None:
    model = FoundationModel()
    scores = score_label_candidates(
        model, "<ASK> classify the evidence <ANSWER>", torch.device("cpu")
    )
    assert set(scores) == set(LABEL_CANDIDATES)
    assert len(scores) == 4
    assert all(torch.isfinite(torch.tensor(value)) for value in scores.values())
    assert choose_candidate_label(scores) in LABEL_CANDIDATES



def test_uagi_018_repeated_seed_run_is_deterministic() -> None:
    kwargs = {
        "steps": 1,
        "batch_size": 1,
        "examples_per_split": 9,
        "learning_rate": 3e-4,
        "max_new_bytes": 8,
        "device": torch.device("cpu"),
        "cpu_threads": 1,
        "deterministic": True,
    }
    first = run_experiment(["a"], [17], **kwargs)
    second = run_experiment(["a"], [17], **kwargs)
    first_seed = first["results"]["a"]["per_seed"][0]
    second_seed = second["results"]["a"]["per_seed"][0]
    assert first_seed["initial_parameter_sha256"] == second_seed["initial_parameter_sha256"]
    assert first_seed["initial_parameter_components_sha256"] == second_seed["initial_parameter_components_sha256"]
    assert first_seed["post_first_step_parameter_sha256"] == second_seed["post_first_step_parameter_sha256"]
    assert first_seed["first_batch_indices"] == second_seed["first_batch_indices"]
    assert first_seed["first_batch_example_losses"] == second_seed["first_batch_example_losses"]
    assert first_seed["first_step_gradient_norm_before_clip"] == second_seed["first_step_gradient_norm_before_clip"]
    assert first_seed["first_step_optimizer_state_sha256"] == second_seed["first_step_optimizer_state_sha256"]
    assert first_seed["final_parameter_sha256"] == second_seed["final_parameter_sha256"]
    assert first_seed["prompt_conditioning"] == second_seed["prompt_conditioning"]
    assert first_seed["prompt_conditioning"]["examples"] == 9
    assert first_seed["prompt_conditioning"]["perturbation_count"] == 9
    assert first_seed["component_ablation"] == second_seed["component_ablation"]
    assert "recurrent_transition_zeroed" in first_seed["component_ablation"]["interventions"]
    assert first_seed["training_loss_trace"] == second_seed["training_loss_trace"]
    assert first_seed["gradient_norm_trace_before_clip"] == second_seed["gradient_norm_trace_before_clip"]
    assert len(first_seed["gradient_norm_trace_before_clip"]) == kwargs["steps"]
    assert first_seed["initial_parameter_components_sha256"]
    assert first_seed["first_batch_indices"] is not None
    assert len(first_seed["first_batch_indices"]) == kwargs["batch_size"]
    assert first_seed["first_step_gradient_norm_before_clip"] >= 0.0
    left = first_seed["ood"]
    right = second_seed["ood"]
    assert left["exact_match"] == right["exact_match"]
    assert left["mean_target_nll"] == right["mean_target_nll"]
    assert left["forced_choice"]["exact_match"] == right["forced_choice"]["exact_match"]
    assert left["forced_choice"]["per_scenario"] == right["forced_choice"]["per_scenario"]



def test_uagi_019_recurrent_gain_variants_preserve_exact_budget() -> None:
    from agi_ai.foundation_memory import FoundationMemoryModel
    from agi_ai.uagi_018_capability_pilot import (
        apply_initialization_variant,
        recurrent_operator_spectral_norm,
    )

    torch.manual_seed(101)
    candidate_a = FoundationModel()
    count_a = sum(parameter.numel() for parameter in candidate_a.parameters())
    norm_a = recurrent_operator_spectral_norm(candidate_a, "a")
    gain_a = apply_initialization_variant(candidate_a, "a", "a_recurrent_up_x0.1")
    assert gain_a == 0.1
    assert sum(parameter.numel() for parameter in candidate_a.parameters()) == count_a == 129_600
    assert recurrent_operator_spectral_norm(candidate_a, "a") == pytest.approx(norm_a * 0.1, rel=1e-5)

    torch.manual_seed(202)
    candidate_b = FoundationMemoryModel()
    count_b = sum(parameter.numel() for parameter in candidate_b.parameters())
    norm_b = recurrent_operator_spectral_norm(candidate_b, "b")
    gain_b = apply_initialization_variant(candidate_b, "b", "b_recurrent_x0.5")
    assert gain_b == 0.5
    assert sum(parameter.numel() for parameter in candidate_b.parameters()) == count_b == 129_600
    assert recurrent_operator_spectral_norm(candidate_b, "b") == pytest.approx(norm_b * 0.5, rel=1e-5)


def test_uagi_019_rejects_cross_candidate_initialization_variants() -> None:
    from agi_ai.uagi_018_capability_pilot import apply_initialization_variant

    with pytest.raises(ValueError, match="not valid"):
        apply_initialization_variant(FoundationModel(), "a", "b_recurrent_x0.5")
