from __future__ import annotations

import pytest

from agi_ai.uagi_013_stress import run_stress_benchmark


def test_stress_benchmark_is_deterministic_and_budget_matched() -> None:
    first = run_stress_benchmark((1, 4, 9), candidate_budget=2)
    second = run_stress_benchmark((1, 4, 9), candidate_budget=2)
    assert first == second
    assert len(first.rows) == 3 * 3 * 3
    assert {row.candidate_budget for row in first.rows} == {2}


def test_omitted_hypothesis_is_never_reported_as_recovered() -> None:
    report = run_stress_benchmark(tuple(range(5)))
    omitted = [row for row in report.rows if row.condition == "omitted_x5_extrapolation"]
    assert omitted
    assert all(not row.target_in_grammar and not row.recovered_target for row in omitted)
    assert all(not row.support_covered and not row.accepted_by_guard for row in omitted)


def test_abstention_guard_does_not_force_candidate_acceptance() -> None:
    report = run_stress_benchmark(tuple(range(5)), minimum_held_out_gain=1e9)
    assert not any(row.accepted_by_guard for row in report.rows)


def test_stress_benchmark_validates_configuration() -> None:
    with pytest.raises(ValueError, match="non-empty and unique"):
        run_stress_benchmark(())
    with pytest.raises(ValueError, match="candidate_budget"):
        run_stress_benchmark((1,), candidate_budget=3)
    with pytest.raises(ValueError, match="minimum_held_out_gain"):
        run_stress_benchmark((1,), minimum_held_out_gain=-1.0)
