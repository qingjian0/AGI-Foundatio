from __future__ import annotations

import pytest

from agi_ai.uagi_017_identifiability import (
    choose_intervention,
    evaluate_intervention,
    generate_intervention_data,
    generate_observational_pair,
    run_uagi_017_benchmark,
)


def test_observationally_equivalent_worlds_have_identical_observations() -> None:
    left, right = generate_observational_pair(17, sample_count=128)
    assert left == right
    assert len(left) == 128


def test_maximum_disagreement_selects_randomized_intervention() -> None:
    choice = choose_intervention()
    assert choice.intervention == "randomize_x"
    assert choice.disagreement == 1.0


def test_abstains_when_no_available_action_separates_hypotheses() -> None:
    choice = choose_intervention(("observe",))
    assert choice.intervention == "abstain"
    assert choice.disagreement == 0.0
    assert "insufficient" in choice.reason.lower()


def test_randomized_intervention_separates_the_two_declared_worlds() -> None:
    confounded = generate_intervention_data(29, "latent_confounder", "randomize_x")
    mechanism = generate_intervention_data(29, "mechanism_interaction", "randomize_x")
    assert evaluate_intervention(confounded, "randomize_x").verdict == "no_detectable_effect"
    assert evaluate_intervention(mechanism, "randomize_x").verdict == "mechanism_effect"


def test_passive_observation_must_not_claim_causal_identification() -> None:
    data = generate_intervention_data(31, "mechanism_interaction", "observe")
    assert evaluate_intervention(data, "observe").verdict == "underdetermined"


def test_active_strategy_outperforms_passive_baseline_on_declared_generator() -> None:
    report = run_uagi_017_benchmark(tuple(range(20)), sample_count=128)
    summaries = {item.strategy: item for item in report.summaries}
    active, random, passive = (summaries[key] for key in
                               ("max_disagreement", "random", "observe_only"))
    assert active.resolved_rate >= 0.9
    assert active.resolved_accuracy == 1.0
    assert active.abstention_rate <= 0.1
    assert passive.resolved_rate == 0.0
    assert passive.abstention_rate == 1.0
    assert 0.0 < random.resolved_rate < 1.0
    assert random.resolved_accuracy == 1.0


def test_invalid_design_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        choose_intervention(("observe", "observe"))
    with pytest.raises(ValueError, match="drawn from"):
        choose_intervention(("unsupported",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 32"):
        generate_observational_pair(1, sample_count=16)
    with pytest.raises(ValueError, match="world must be"):
        generate_intervention_data(1, "unknown", "randomize_x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        run_uagi_017_benchmark((1,), decision_threshold=0.0)
