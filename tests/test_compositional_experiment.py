from scripts.run_compositional_world_experiment import run_experiment, run_seed


def test_seeded_experiment_is_reproducible() -> None:
    assert run_seed(17) == run_seed(17)


def test_multi_seed_report_separates_coverage_and_accuracy() -> None:
    result = run_experiment([17, 23, 31])
    assert result["experiment"] == "uagi-020-held-out-compositional-mechanism-v1"
    assert len(result["per_seed"]) == 3
    assert 0.0 <= result["mean_coverage"] <= 1.0
    assert 0.0 <= result["mean_unconditional_exact_match"] <= 1.0
    assert all("no_change_baseline_accuracy" in row for row in result["per_seed"])
