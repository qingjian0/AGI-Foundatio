from __future__ import annotations

from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates


def test_compiler_emits_100_concrete_graph_specs_with_positive_counts() -> None:
    compiled = compile_portfolio(generate_candidates())
    assert len(compiled) == 100
    assert len({item["candidate_id"] for item in compiled}) == 100
    for item in compiled:
        graph = item["compiled_graph"]
        assert graph["schema_version"] == "g0-graph-v1"
        assert graph["parameter_count"] > 0
        assert graph["active_parameter_count_per_token"] > 0
        assert graph["input"]["vocab_size"] == 256
        assert graph["output"]["vocab_size"] == 256
        assert graph["components"]
        assert item["parameter_status"] == "formula_counted_not_instantiated"
        assert graph["budget_calibration"]["selected_width"] == graph["width"]
        assert abs(graph["parameter_delta"]) / graph["parameter_target"] <= 0.05


def test_external_memory_is_not_counted_as_trainable_parameters() -> None:
    compiled = compile_portfolio(generate_candidates())
    memory_models = [item for item in compiled if item["family"] in {"episodic_memory", "hierarchical_memory"}]
    assert all(item["compiled_graph"]["runtime_state"]["external_memory_slots"] > 0 for item in memory_models)
    assert all(item["compiled_graph"]["parameter_count"] < 1_000_000 for item in memory_models)


def test_moe_reports_total_and_active_parameter_counts_separately() -> None:
    compiled = compile_portfolio(generate_candidates())
    moe = [item for item in compiled if item["family"] == "mixture_of_experts"]
    assert len(moe) == 7
    assert all(item["compiled_graph"]["active_parameter_count_per_token"] <= item["compiled_graph"]["parameter_count"] for item in moe)


def test_budget_matching_preserves_architecture_profile_and_runtime_state() -> None:
    compiled = compile_portfolio(generate_candidates())
    assert {item["compiled_graph"]["budget_calibration"]["method"] for item in compiled} == {
        "nearest_formula_count_over_width_grid"
    }
    assert all(item["compiled_graph"]["profile_width"] in {32, 48, 64} for item in compiled)
    assert all(item["compiled_graph"]["width"] % 4 == 0 for item in compiled)
