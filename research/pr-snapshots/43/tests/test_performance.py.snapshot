from __future__ import annotations

import pytest

from agi_ai.performance import benchmark_once, benchmark_sweep, percentile


def test_percentile_uses_nearest_rank() -> None:
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.50) == 2.0
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.95) == 4.0


def test_percentile_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        percentile([], 0.5)
    with pytest.raises(ValueError):
        percentile([1.0], 1.1)


def test_benchmark_once_reports_all_tasks() -> None:
    result = benchmark_once(
        workload="io", task_count=6, workers=2, io_delay=0.0001
    )
    assert result["tasks"] == 6
    assert result["completed"] == 6
    assert result["failures"] == 0
    assert result["success_rate"] == 1.0
    assert result["throughput_tasks_per_second"] > 0


def test_sweep_compares_worker_counts_to_one_worker() -> None:
    report = benchmark_sweep(
        workload="io",
        task_count=4,
        worker_counts=[1, 2],
        repeats=2,
        warmups=0,
        io_delay=0.0001,
    )
    assert report["schema_version"] == 1
    assert report["baseline_workers"] == 1
    assert [row["workers"] for row in report["results"]] == [1, 2]
    assert all(row["success_rate_min"] == 1.0 for row in report["results"])
    assert report["results"][0]["speedup_vs_one_worker"] == pytest.approx(1.0)


def test_invalid_worker_sweep_is_rejected() -> None:
    with pytest.raises(ValueError):
        benchmark_sweep(worker_counts=[1, 1])
