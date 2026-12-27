from __future__ import annotations

import pytest

from agi_ai.mechanism_discovery import (
    Mechanism,
    MechanismCase,
    choose_discriminating_intervention,
    evaluate_hypothesis_expansion,
    score_mechanism,
)


def linear(name: str, coefficient: float) -> Mechanism:
    return Mechanism(
        name,
        lambda context, intervention: coefficient * intervention.get("x", 0.0),
    )


def cases(coefficient: float, xs: list[float]) -> list[MechanismCase]:
    return [
        MechanismCase({}, {"x": x}, coefficient * x)
        for x in xs
    ]


def test_discovery_expands_closed_set_when_candidate_wins_held_out() -> None:
    incumbent = linear("constant_zero", 0.0)
    hidden = linear("causal_x", 2.0)
    report = evaluate_hypothesis_expansion(
        incumbent,
        [linear("wrong_slope", 1.0), hidden],
        cases(2.0, [1.0, 2.0, 3.0]),
        cases(2.0, [4.0, 5.0]),
        minimum_improvement=1.0,
    )
    assert report.accepted is True
    assert report.candidate is not None
    assert report.candidate.name == "causal_x"
    assert report.candidate.mean_squared_error == 0.0
    assert report.reason == "held_out_improvement"


def test_held_out_rejects_discovery_overfit() -> None:
    incumbent = linear("incumbent", 1.0)
    candidate = Mechanism(
        "overfit",
        lambda context, intervention: (
            2.0 * intervention.get("x", 0.0)
            if intervention.get("x", 0.0) <= 2.0
            else 100.0
        ),
    )
    report = evaluate_hypothesis_expansion(
        incumbent, [candidate],
        cases(2.0, [1.0, 2.0]),
        cases(1.0, [3.0, 4.0]),
    )
    assert report.accepted is False
    assert report.reason == "held_out_test_rejected_candidate"


def test_intervention_selection_maximizes_model_disagreement() -> None:
    models = [linear("zero", 0.0), linear("two_x", 2.0)]
    intervention, disagreement = choose_discriminating_intervention(
        models, [{"x": 1.0}, {"x": 3.0}]
    )
    assert intervention == {"x": 3.0}
    assert disagreement == 9.0


def test_scoring_rejects_non_finite_predictions() -> None:
    broken = Mechanism("broken", lambda context, intervention: float("nan"))
    with pytest.raises(ValueError, match="predictions"):
        score_mechanism(broken, cases(1.0, [1.0]))


def test_expansion_validates_splits_and_margin() -> None:
    incumbent = linear("base", 0.0)
    with pytest.raises(ValueError, match="at least one"):
        evaluate_hypothesis_expansion(
            incumbent, [linear("new", 1.0)], [], cases(1.0, [1.0])
        )
    with pytest.raises(ValueError, match="minimum_improvement"):
        evaluate_hypothesis_expansion(
            incumbent, [linear("new", 1.0)], cases(1.0, [1.0]),
            cases(1.0, [2.0]), minimum_improvement=-1.0,
        )
