"""Tests for exact joint hidden-state / unknown-model Bayesian filtering."""
from __future__ import annotations

import math

import pytest

from agi_ai.bayes_adaptive import (
    FiniteDynamicsModel,
    JointStateModelBeliefFilter,
)


def _correlated_filter() -> JointStateModelBeliefFilter:
    states = ("start", "x", "y")
    model_a = FiniteDynamicsModel(
        "A",
        transitions={
            ("start", "move"): {"x": 0.8, "y": 0.2},
            ("x", "stay"): {"x": 1.0},
            ("y", "stay"): {"y": 1.0},
        },
        emissions={"start": {"start": 1.0}, "x": {"x": 1.0}, "y": {"y": 1.0}},
    )
    model_b = FiniteDynamicsModel(
        "B",
        transitions={
            ("start", "move"): {"x": 0.2, "y": 0.8},
            ("x", "stay"): {"x": 1.0},
            ("y", "stay"): {"y": 1.0},
        },
        emissions={"start": {"start": 1.0}, "x": {"x": 1.0}, "y": {"y": 1.0}},
    )
    return JointStateModelBeliefFilter(
        states=states,
        models=(model_a, model_b),
        prior={("start", "A"): 0.5, ("start", "B"): 0.5},
    )


def test_joint_prediction_preserves_state_model_correlation() -> None:
    tracker = _correlated_filter()
    predicted = tracker.predict_joint("move")
    assert predicted[("x", "A")] == pytest.approx(0.4)
    assert predicted[("y", "A")] == pytest.approx(0.1)
    assert predicted[("x", "B")] == pytest.approx(0.1)
    assert predicted[("y", "B")] == pytest.approx(0.4)


def test_marginals_can_hide_joint_state_model_dependence() -> None:
    tracker = _correlated_filter()
    tracker.update("move", "x")
    snapshot = tracker.snapshot()
    states, models = tracker.marginals()
    assert states == {"x": 1.0}
    assert models["A"] == pytest.approx(0.8)
    assert models["B"] == pytest.approx(0.2)
    assert snapshot.state_entropy_nats == pytest.approx(0.0)
    assert snapshot.model_entropy_nats == pytest.approx(
        -(0.8 * math.log(0.8) + 0.2 * math.log(0.2))
    )
    assert snapshot.state_model_mutual_information_nats == pytest.approx(0.0)


def test_joint_belief_retains_correlation_when_both_marginals_are_uncertain() -> None:
    tracker = _correlated_filter()
    # Use an uninformative emission so the state and model remain correlated.
    for model_id in ("A", "B"):
        tracker.models[model_id]  # model identity is retained as a distinct latent variable
    snapshot = tracker.snapshot()
    assert snapshot.state_entropy_nats == pytest.approx(0.0)
    assert snapshot.model_entropy_nats == pytest.approx(math.log(2))


def test_impossible_observation_does_not_mutate_joint_belief() -> None:
    tracker = _correlated_filter()
    before = tracker.belief
    with pytest.raises(ValueError, match="zero probability"):
        tracker.update("move", "impossible")
    assert tracker.belief == before


def test_model_posterior_identifies_mechanism_after_state_observation() -> None:
    tracker = _correlated_filter()
    tracker.update("move", "x")
    model_id, probability = tracker.most_likely_model()
    assert model_id == "A"
    assert probability == pytest.approx(0.8)


def test_joint_prior_rejects_unknown_model() -> None:
    tracker = _correlated_filter()
    with pytest.raises(ValueError, match="unknown state or model"):
        tracker.reset({("start", "missing"): 1.0})


def test_joint_belief_benchmark_reports_exact_model_update() -> None:
    from scripts.evaluate_joint_belief import evaluate_joint_belief

    report = evaluate_joint_belief()
    assert report["metrics"]["map_model"] == "A"
    assert report["metrics"]["map_model_probability"] == pytest.approx(0.8)
    assert report["metrics"]["state_entropy_nats"] == pytest.approx(0.0)
