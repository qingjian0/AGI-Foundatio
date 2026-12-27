from __future__ import annotations

import pytest
import torch

from scripts.run_retrieval_stress_ablation_v03 import (
    RetrievalHeads, add_unknown, run,
)
from scripts.architecture_retrieval_stress_v03 import build_suite, parse_prompt


def test_unknown_augmentation_uses_multichar_absent_keys():
    rows = build_suite(seed=17, examples_per_fact_count=1)["train"]
    expanded = add_unknown(rows)
    unknown = expanded[len(rows):]
    assert len(unknown) == len(rows)
    assert all(row.target == "UNKNOWN" for row in unknown)
    absent_keys = [parse_prompt(row.prompt)[1] for row in unknown]
    for row, key in zip(unknown, absent_keys, strict=True):
        facts, _ = parse_prompt(row.prompt)
        prefix = facts[0][0][:-3]
        assert key.startswith(prefix)
        assert len(key) == len(facts[0][0])
        assert key[-3:].isdigit()
    assert len(absent_keys) == len(set(absent_keys))
    assert all(row.metadata["target_key"] == key for row, key in zip(unknown, absent_keys, strict=True))
    assert all(key not in {fact_key for fact_key, _ in parse_prompt(row.prompt)[0]}
               for row, key in zip(unknown, absent_keys, strict=True))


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
    assert result["protocol"]["max_prompt_bytes"] > result["protocol"]["original_context_length"]
    assert result["train"]["examples"] > 0
    assert set(result["evaluation"]) == {
        "assignment_ood", "key_ood", "format_ood", "unknown_ood"
    }
    if arm in {"B2", "B3"}:
        assert set(result["cross_controls"]) == set(result["evaluation"])
        assert result["cross_controls_status"] == "valid_both_learned_heads_trained"
        for split in result["cross_controls"].values():
            c0 = split["C0_oracle_locator_oracle_copy"]
            if c0["examples"] == 0:
                assert c0["joint_exact_match"] is None
                assert c0["locator_accuracy"] is None
                assert c0["copy_exact_match"] is None
            else:
                assert c0["joint_exact_match"] == 1.0
                assert c0["locator_accuracy"] == 1.0
                assert c0["copy_exact_match"] == 1.0
    else:
        assert result["cross_controls"] is None
        assert result["cross_controls_status"] == "not_applicable_untrained_pointer_copy_head"
    for metrics in result["evaluation"].values():
        assert "answerable_exact_match" in metrics
        assert "false_unknown_rate" in metrics
        assert "unknown_false_accept_rate" in metrics


def test_training_unknown_keys_are_disjoint_from_heldout_unknown_keys():
    suite = build_suite(seed=17, examples_per_fact_count=4)
    heldout = {
        row.metadata["target_key"] for row in suite["unknown_ood"]
    }
    expanded = add_unknown(suite["train"], reserved_keys=set(heldout))
    train_unknown = {
        row.metadata["target_key"] for row in expanded[len(suite["train"]):]
    }
    assert len(heldout) == 24
    assert len(train_unknown) == 24
    assert train_unknown.isdisjoint(heldout)


def test_assignment_and_format_views_reuse_same_heldout_unknown_keys():
    suite = build_suite(seed=29, examples_per_fact_count=4)
    by_serial = {
        row.sample_id.removesuffix("-unknown").rsplit("-", 1)[-1]: row.metadata["target_key"]
        for row in suite["unknown_ood"]
    }
    assignment = add_unknown(suite["assignment_ood"], absent_keys_by_serial=by_serial)
    formatted = add_unknown(suite["format_ood"], absent_keys_by_serial=by_serial)
    assignment_keys = {
        row.sample_id.removesuffix("-unknown").rsplit("-", 1)[-1]: row.metadata["target_key"]
        for row in assignment[len(suite["assignment_ood"]):]
    }
    format_keys = {
        row.sample_id.removesuffix("-unknown").rsplit("-", 1)[-1]: row.metadata["target_key"]
        for row in formatted[len(suite["format_ood"]):]
    }
    assert assignment_keys == format_keys == by_serial
