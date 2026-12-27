from __future__ import annotations

import pytest

from agi_ai.change_point_benchmark import (
    SCENARIOS,
    benchmark_as_dicts,
    run_change_detection_benchmark,
)


def test_benchmark_covers_null_shift_drift_and_noise_misspecification() -> None:
    assert {scenario.name for scenario in SCENARIOS} == {
        "stationary_iid",
        "abrupt_mean_shift",
        "gradual_mean_drift",
        "autocorrelated_null",
        "heteroscedastic_null",
    }


def test_benchmark_is_seed_reproducible_and_returns_complete_metrics() -> None:
    first = run_change_detection_benchmark(trials=4, length=200, seed=19)
    second = run_change_detection_benchmark(trials=4, length=200, seed=19)
    assert first == second
    assert len(first) == len(SCENARIOS) * 2
    for metric in first:
        assert metric.trials == 4
        assert 0.0 <= metric.false_alarm_rate <= 1.0
        if metric.detection_rate is not None:
            assert 0.0 <= metric.detection_rate <= 1.0
        if metric.median_detection_delay is not None:
            assert metric.median_detection_delay >= 0


def test_benchmark_distinguishes_no_change_from_change_metrics() -> None:
    metrics = run_change_detection_benchmark(trials=2, length=200)
    by_scenario = {(item.scenario, item.detector): item for item in metrics}
    assert by_scenario[("stationary_iid", "cusum")].detection_rate is None
    assert by_scenario[("abrupt_mean_shift", "cusum")].detection_rate is not None


def test_benchmark_validates_budget_and_exports_json_ready_values() -> None:
    with pytest.raises(ValueError, match="trials"):
        run_change_detection_benchmark(trials=0)
    with pytest.raises(ValueError, match="length"):
        run_change_detection_benchmark(length=100)
    rows = benchmark_as_dicts(trials=1, length=200)
    assert isinstance(rows[0]["false_alarm_rate"], float)
    assert rows[0]["scenario"] == "stationary_iid"
