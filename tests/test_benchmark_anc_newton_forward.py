from __future__ import annotations

import torch

from scripts.benchmark_anc_newton_forward import benchmark_pair


def test_newton_affine_scan_matches_serial_and_reports_timing() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(17)
    groups, dim, length = 3, 4, 31
    raw = torch.randn(groups, dim, dim) * 0.08
    row_sum = raw.abs().sum(dim=-1, keepdim=True)
    weight = raw / (row_sum / 0.8).clamp_min(1)
    x = torch.randn(1, length, groups, dim) * 0.5
    state = torch.zeros(1, groups, dim)
    report = benchmark_pair(x, weight, state, budget=5, warmup=0, repeats=1)
    assert report["newton_accepted_all_repeats"] is True
    assert report["max_state_abs_error"] <= 2e-5
    assert report["serial_median_seconds"] > 0
    assert report["newton_scan_median_seconds"] > 0
    assert report["speedup_serial_over_newton_scan"] > 0


def test_newton_benchmark_rejects_invalid_budget() -> None:
    x = torch.zeros(1, 4, 2, 4)
    w = torch.zeros(2, 4, 4)
    state = torch.zeros(1, 2, 4)
    try:
        benchmark_pair(x, w, state, budget=0, warmup=0, repeats=1)
    except ValueError as error:
        assert "budget" in str(error)
    else:
        raise AssertionError("zero Newton budget must be rejected")


def test_newton_budget_sweep_records_updates_and_fallback_status() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(29)
    groups, dim, length = 2, 4, 19
    raw = torch.randn(groups, dim, dim) * 0.07
    row_sum = raw.abs().sum(dim=-1, keepdim=True)
    weight = raw / (row_sum / 0.8).clamp_min(1)
    x = torch.randn(1, length, groups, dim) * 0.5
    state = torch.zeros(1, groups, dim)
    report = benchmark_pair(
        x, weight, state, budget=5, warmup=0, repeats=1, budget_sweep=(1, 2, 3),
    )
    sweep = report["newton_budget_sweep"]
    assert [row["budget"] for row in sweep] == [1, 2, 3]
    for row in sweep:
        assert len(row["affine_prefix_updates_per_timed_run"]) == 1
        assert 0 <= row["affine_prefix_updates_per_timed_run"][0] <= row["budget"]
        assert row["median_seconds"] > 0
        assert row["accepted_all_timed_runs"] is (
            not row["serial_fallback_observed"]
        )
        if row["accepted_all_timed_runs"]:
            assert row["max_state_abs_error_when_accepted"] <= 2e-5
        else:
            assert row["max_state_abs_error_when_accepted"] is None
