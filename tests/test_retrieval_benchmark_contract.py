from __future__ import annotations

import pytest

from scripts.retrieval_benchmark_contract import (
    parse_prompt, symbolic_lookup, run_contract,
)
from scripts.run_retrieval_diagnostic import build_retrieval_examples


def test_symbolic_and_oracle_baselines_solve_all_ood_examples():
    result = run_contract(seed=17, examples_per_condition=2)
    assert result["status"] == "PASS"
    assert result["baseline_ood_exact_match"]["symbolic_lookup"] == 1.0
    assert result["baseline_ood_exact_match"]["oracle_locator_copy"] == 1.0
    assert result["assignment_overlap_count"] == 0


def test_symbolic_parser_uses_query_key_not_target_metadata():
    row = build_retrieval_examples(29, "ood", 1)[0]
    changed = type(row)(row.task, row.split, row.prompt, row.target,
                        {**row.metadata, "target_index": "11", "target_value": "999999"})
    assert symbolic_lookup(changed) == row.target


def test_parser_rejects_malformed_prompts():
    import pytest
    with pytest.raises(ValueError):
        parse_prompt("not a retrieval prompt")


def test_manifest_contains_complete_factor_grid():
    result = run_contract(seed=43, examples_per_condition=1)
    assert result["condition_count"] == 27
    assert result["train_examples"] == 27
    assert result["ood_examples"] == 27
    assert all(row["example_sha256"] for row in result["ood_manifest"])
