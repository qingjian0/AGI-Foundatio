"""Tests for exact finite-state Bayesian belief filtering."""
from __future__ import annotations

import math

import pytest

from agi_ai.belief_state import (
    FiniteBeliefFilter,
    build_gridworld_belief_filter,
)
from agi_ai.world_model import GridWorld, WorldSpec


def _two_state_filter() -> FiniteBeliefFilter:
    return FiniteBeliefFilter(
        states=("A", "B"),
        transitions={
            ("A", "stay"): {"A": 0.8, "B": 0.2},
            ("B", "stay"): {"A": 0.1, "B": 0.9},
        },
        emissions={
            "A": {"red": 0.9, "blue": 0.1},
            "B": {"red": 0.2, "blue": 0.8},
        },
        prior={"A": 0.5, "B": 0.5},
    )


def test_bayesian_update_matches_predict_correct_calculation() -> None:
    tracker = _two_state_filter()
    posterior = tracker.update("stay", "red")
    probabilities = dict(posterior.probabilities)

    # Predict: A=.45, B=.55. Correct with P(red|A)=.9, P(red|B)=.2.
    # Unnormalized posterior: A=.405, B=.11.
    assert probabilities["A"] == pytest.approx(0.405 / 0.515)
    assert probabilities["B"] == pytest.approx(0.11 / 0.515)
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert posterior.entropy_nats > 0.0
    assert posterior.effective_states == pytest.approx(math.exp(posterior.entropy_nats))


def test_predictive_observation_distribution_is_normalized() -> None:
    tracker = _two_state_filter()
    distribution = tracker.predict_observations("stay")
    assert distribution["red"] == pytest.approx(0.515)
    assert distribution["blue"] == pytest.approx(0.485)
    assert sum(distribution.values()) == pytest.approx(1.0)


def test_impossible_observation_does_not_mutate_belief() -> None:
    tracker = _two_state_filter()
    before = tracker.belief
    with pytest.raises(ValueError, match="zero probability"):
        tracker.update("stay", "green")
    assert tracker.belief == before


def test_reset_restores_prior_and_accepts_episode_specific_prior() -> None:
    tracker = _two_state_filter()
    tracker.update("stay", "red")
    tracker.reset()
    assert tracker.belief == {"A": 0.5, "B": 0.5}
    tracker.reset({"B": 1.0})
    assert tracker.belief == {"B": 1.0}


def test_rejects_non_normalized_transition_distribution() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        FiniteBeliefFilter(
            states=("A", "B"),
            transitions={("A", "stay"): {"A": 0.4, "B": 0.4}},
            emissions={"A": {"x": 1.0}, "B": {"x": 1.0}},
            prior={"A": 1.0},
        )


def test_gridworld_filter_resolves_hidden_phase_after_disambiguating_actions() -> None:
    world = GridWorld(
        WorldSpec(
            width=4,
            height=2,
            moving_obstacle_path=((2, 0), (3, 1)),
            goal_position=(3, 0),
        ),
        observation_radius=0,
    )
    tracker = build_gridworld_belief_filter(world)
    initial_states = tracker.belief
    assert len(initial_states) == 2
    assert set(initial_states.values()) == {0.5}

    # At x=0 then x=1, neither phase is visible with radius zero.
    actual = world.initial_state()
    first = world.step(actual, "RIGHT")
    first_snapshot = tracker.update("RIGHT", first.observation)
    assert dict(first_snapshot.probabilities)[
        type(actual)(1, 0, 1, False)
    ] == pytest.approx(0.5)
    assert len(tracker.belief) == 2

    # The next action is blocked only when the next phase places the obstacle at x=2.
    second = world.step(first.next_state, "RIGHT")
    second_snapshot = tracker.update("RIGHT", second.observation)
    assert dict(second_snapshot.probabilities) == {
        type(actual)(1, 0, 0, False): 1.0
    }
    assert second_snapshot.entropy_nats == pytest.approx(0.0)


def test_gridworld_filter_rejects_invalid_initial_location() -> None:
    world = GridWorld(
        WorldSpec(
            width=3,
            height=3,
            static_obstacles=frozenset({(1, 1)}),
            goal_position=(2, 2),
        )
    )
    with pytest.raises(ValueError, match="obstacle"):
        build_gridworld_belief_filter(world, initial_position=(1, 1))


def test_hidden_phase_benchmark_resolves_both_initial_phases() -> None:
    from scripts.evaluate_belief_filter import evaluate_hidden_phase_filter

    report = evaluate_hidden_phase_filter()
    assert report["metrics"]["final_phase_accuracy"] == 1.0
    assert report["metrics"]["mean_probability_on_true_phase"] == 1.0
    assert report["metrics"]["mean_final_belief_entropy_nats"] == pytest.approx(0.0)
    assert report["metrics"]["initial_belief_entropy_nats"] == pytest.approx(math.log(2))


def test_expected_information_gain_selects_disambiguating_probe() -> None:
    tracker = FiniteBeliefFilter(
        states=("A", "B", "A_probe", "B_probe", "A_blind", "B_blind"),
        transitions={
            ("A", "probe"): {"A_probe": 1.0},
            ("B", "probe"): {"B_probe": 1.0},
            ("A", "blind"): {"A_blind": 1.0},
            ("B", "blind"): {"B_blind": 1.0},
        },
        emissions={
            "A": {"start": 1.0},
            "B": {"start": 1.0},
            "A_probe": {"red": 1.0},
            "B_probe": {"blue": 1.0},
            "A_blind": {"same": 1.0},
            "B_blind": {"same": 1.0},
        },
        prior={"A": 0.5, "B": 0.5},
    )
    assert tracker.expected_information_gain("probe") == pytest.approx(math.log(2))
    assert tracker.expected_information_gain("blind") == pytest.approx(0.0)
    assert tracker.select_information_gain_action(("blind", "probe")) == (
        "probe",
        pytest.approx(math.log(2)),
    )


def test_gridworld_filter_rejects_locked_door_initial_location() -> None:
    world = GridWorld(
        WorldSpec(
            width=3,
            height=3,
            key_position=(0, 1),
            door_position=(1, 1),
            goal_position=(2, 2),
        )
    )
    with pytest.raises(ValueError, match="locked door"):
        build_gridworld_belief_filter(world, initial_position=(1, 1))


def test_noisy_emissions_preserve_uncertainty_and_update_probabilistically() -> None:
    tracker = FiniteBeliefFilter(
        states=("A", "B"),
        transitions={
            ("A", "stay"): {"A": 1.0},
            ("B", "stay"): {"B": 1.0},
        },
        emissions={
            "A": {"red": 0.8, "blue": 0.2},
            "B": {"red": 0.3, "blue": 0.7},
        },
        prior={"A": 0.5, "B": 0.5},
    )
    snapshot = tracker.update("stay", "red")
    posterior = dict(snapshot.probabilities)
    assert posterior["A"] == pytest.approx(0.8 / 1.1)
    assert posterior["B"] == pytest.approx(0.3 / 1.1)
    assert 0.0 < posterior["A"] < 1.0
    assert snapshot.entropy_nats > 0.0
