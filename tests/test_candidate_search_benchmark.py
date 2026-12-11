from __future__ import annotations

import pytest

from agi_ai.candidate_search_benchmark import (
    STRATEGIES,
    run_candidate_search_benchmark,
)


def test_benchmark_uses_equal_candidate_model_budget() -> None:
    report = run_candidate_search_benchmark((3, 7, 11), candidate_budget=2)
    assert len(report.rows) == 3 * 4 * len(STRATEGIES)
    assert {row.candidate_models_scored for row in report.rows} == {2}
    assert {row.candidate_budget for row in report.rows} == {2}


def test_failure_guided_search_recovers_each_declared_hidden_term() -> None:
    report = run_candidate_search_benchmark(tuple(range(8)), candidate_budget=2)
    guided = next(item for item in report.summaries if item.strategy == "failure_guided")
    assert guided.target_recall_rate == 1.0


def test_benchmark_is_deterministic_and_keeps_held_out_out_of_selection() -> None:
    first = run_candidate_search_benchmark((2, 5), candidate_budget=1)
    second = run_candidate_search_benchmark((2, 5), candidate_budget=1)
    assert first == second
    assert all(row.candidate_models_scored == 1 for row in first.rows)


def test_benchmark_rejects_invalid_seed_and_budget_inputs() -> None:
    with pytest.raises(ValueError, match="at least one seed"):
        run_candidate_search_benchmark(())
    with pytest.raises(ValueError, match="unique"):
        run_candidate_search_benchmark((1, 1))
    with pytest.raises(ValueError, match="candidate_budget"):
        run_candidate_search_benchmark((1,), candidate_budget=3)
