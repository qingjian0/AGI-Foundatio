from __future__ import annotations

import pytest

from agi_ai.failure_guided_generation import FeatureTerm, generate_residual_candidates
from agi_ai.mechanism_discovery import Mechanism, MechanismCase, evaluate_hypothesis_expansion


def test_residual_generator_discovers_missing_interaction() -> None:
    incumbent = Mechanism("zero", lambda context, intervention: 0.0)
    discovery = [
        MechanismCase({"c": c}, {"x": x}, 3.0 * c * x)
        for c, x in [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0), (2.0, 2.0)]
    ]
    report = generate_residual_candidates(
        incumbent, discovery,
        [FeatureTerm("context", "c"), FeatureTerm("intervention", "x"),
         FeatureTerm("interaction", "c", "x")],
    )
    assert report.attempted_terms == 3
    assert report.usable_terms == 3
    interaction = next(c for c in report.candidates if "context:c*intervention:x" in c.name)
    assert interaction.predict({"c": 3.0}, {"x": 4.0}) == pytest.approx(36.0)


def test_generated_candidate_must_still_pass_held_out_evaluation() -> None:
    incumbent = Mechanism("zero", lambda context, intervention: 0.0)
    discovery = [MechanismCase({}, {"x": x}, 2.0 * x) for x in (1.0, 2.0, 3.0)]
    generated = generate_residual_candidates(
        incumbent, discovery, [FeatureTerm("intervention", "x")]
    )
    held_out = [MechanismCase({}, {"x": 4.0}, 8.0)]
    report = evaluate_hypothesis_expansion(
        incumbent, generated.candidates, discovery, held_out
    )
    assert report.accepted
    assert report.candidate is not None


def test_generator_rejects_invalid_threshold_and_empty_data() -> None:
    base = Mechanism("base", lambda context, intervention: 0.0)
    with pytest.raises(ValueError, match="discovery"):
        generate_residual_candidates(base, [], [FeatureTerm("intervention", "x")])
    with pytest.raises(ValueError, match="minimum_residual_correlation"):
        generate_residual_candidates(
            base, [MechanismCase({}, {"x": 1.0}, 1.0)],
            [FeatureTerm("intervention", "x")], minimum_residual_correlation=2.0,
        )


def test_zero_feature_is_skipped() -> None:
    base = Mechanism("base", lambda context, intervention: 0.0)
    report = generate_residual_candidates(
        base, [MechanismCase({}, {"x": 0.0}, 1.0)],
        [FeatureTerm("intervention", "x")],
    )
    assert report.candidates == ()
    assert report.usable_terms == 0
