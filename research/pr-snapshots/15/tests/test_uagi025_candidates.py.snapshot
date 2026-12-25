from __future__ import annotations

from agi_ai.benchmark import build_partitioned_suite
from scripts.uagi025_candidates import candidate_set


def test_delayed_retrieval_candidates_include_all_prompt_values() -> None:
    row = next(
        item for item in build_partitioned_suite(seed=17, examples_per_task=2)["test"]
        if item.task == "delayed_retrieval"
    )
    candidates, valid = candidate_set({
        "task": row.task, "prompt": row.prompt, "target": row.target,
    })
    assert len(candidates) == 9
    assert row.target in candidates
    assert valid == {row.target}


def test_binary_and_selective_candidate_domains_are_complete() -> None:
    partitions = build_partitioned_suite(seed=17, examples_per_task=1)
    binary = next(item for item in partitions["test"] if item.task == "causal_intervention")
    binary_candidates, binary_valid = candidate_set({
        "task": binary.task, "prompt": binary.prompt, "target": binary.target,
    })
    assert binary_candidates == ["0", "1"]
    assert binary_valid == {binary.target}

    selective = next(item for item in partitions["test"] if item.task == "selective_unknown")
    selective_candidates, selective_valid = candidate_set({
        "task": selective.task, "prompt": selective.prompt, "target": selective.target,
    })
    assert set(selective_candidates) == {"blue", "red", "UNKNOWN"}
    assert selective_valid == {selective.target}


def test_sequential_transition_uses_full_state_domain() -> None:
    row = next(
        item for item in build_partitioned_suite(seed=29, examples_per_task=1)["ood"]
        if item.task == "sequential_transition"
    )
    candidates, valid = candidate_set({
        "task": row.task, "prompt": row.prompt, "target": row.target,
    })
    assert candidates == [str(value) for value in range(16)]
    assert valid == {row.target}


def test_grid_candidates_are_valid_shortest_paths_plus_longer_detours() -> None:
    row = next(
        item for item in build_partitioned_suite(seed=43, examples_per_task=4)["ood"]
        if item.task == "grid_planning"
    )
    candidates, valid = candidate_set({
        "task": row.task, "prompt": row.prompt, "target": row.target,
    })
    assert row.target in valid
    assert valid.issubset(set(candidates))
    assert any(len(candidate) > len(row.target) for candidate in candidates)
