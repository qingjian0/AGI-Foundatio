from __future__ import annotations

import pytest

from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates
from scripts.run_g1_candidate import run_candidate


def test_g1_candidate_screen_emits_reproducible_metrics() -> None:
    candidate = next(item for item in generate_candidates() if item["family"] == "transformer")
    compiled = next(
        item for item in compile_portfolio(generate_candidates())
        if item["candidate_id"] == candidate["candidate_id"]
    )
    report = run_candidate(
        candidate["candidate_id"],
        seed=17,
        steps=1,
        batch_size=2,
        train_limit=4,
        ood_limit=2,
        max_new_bytes=6,
        profile_flops=False,
    )

    assert report["schema_version"] == "g1-screen-v1"
    assert report["candidate_id"] == candidate["candidate_id"]
    assert report["protocol"]["dataset_sha256"]
    assert report["parameters"]["total_trainable"] == compiled["compiled_graph"]["parameter_count"]
    assert report["train"]["total"] == 4
    assert report["ood"]["total"] == 2
    assert 0.0 <= report["ood"]["exact_match"] <= 1.0
    assert report["optimization"]["processed_input_tokens"] > 0
    assert report["optimization"]["input_tokens_per_second"] > 0
    assert report["compute"]["profiled_forward_operator_flops"] is None


def test_g1_rejects_unknown_candidate_id() -> None:
    with pytest.raises(ValueError, match="unknown candidate id"):
        run_candidate("NO-SUCH-CANDIDATE", steps=1, train_limit=1, ood_limit=1, profile_flops=False)
