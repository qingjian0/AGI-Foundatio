from __future__ import annotations

import pytest

from scripts.run_retrieval_stress_ablation_v03 import (
    RetrievalHeads, add_unknown, run,
)
from scripts.architecture_retrieval_stress_v03 import build_suite


def test_unknown_augmentation_uses_multichar_absent_keys():
    rows = build_suite(seed=17, examples_per_fact_count=1)["train"]
    expanded = add_unknown(rows)
    unknown = expanded[len(rows):]
    assert len(unknown) == len(rows)
    assert all(row.target == "UNKNOWN" for row in unknown)
    assert all(row.prompt.endswith("QUERY[M9999] <A>") or ";Q=M9999 <A>" in row.prompt
               for row in unknown)


def test_locator_head_has_32_positions_and_utf8_copy_capacity():
    import torch
    heads = RetrievalHeads(16)
    hidden = torch.randn(1, 100, 16)
    position, pointer, length, route = heads(hidden, 100)
    assert position.shape == (1, 32)
    assert pointer.shape == (1, 100)
    assert length.shape == (1, 16)
    assert route.shape == (1, 2)


@pytest.mark.parametrize("arm", ["B0", "B1", "B2", "B3"])
def test_one_step_overfit_smoke_runs_full_context(arm):
    result = run(arm, 17, steps=1, batch_size=1, examples_per_fact_count=1)
    assert result["protocol"]["runtime_context_length"] >= result["protocol"]["max_prompt_bytes"]
    assert result["protocol"]["runtime_context_length"] >= (
        result["protocol"]["max_prompt_bytes"] + result["protocol"]["max_target_bytes"]
    )
    assert result["protocol"]["max_prompt_bytes"] > result["protocol"]["original_context_length"]
    assert result["train"]["examples"] > 0
    assert set(result["evaluation"]) == {
        "assignment_ood", "key_ood", "format_ood", "unknown_ood"
    }
