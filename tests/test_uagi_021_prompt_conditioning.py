from __future__ import annotations

import pytest

from agi_ai.uagi_021_prompt_conditioning import (
    SCORE_RANGE_TOLERANCE,
    _analyze_rows,
    analyze_report,
)


def _row(scores: dict[str, float], winner: str) -> dict:
    return {"label_nll": scores, "best_label": winner}


def test_detects_near_prompt_invariant_scores() -> None:
    rows = [
        _row({"ABSTAIN": 10.0, "EFFECT": 8.0}, "EFFECT"),
        _row({"ABSTAIN": 10.0 + 1e-6, "EFFECT": 8.0 - 1e-6}, "EFFECT"),
    ]
    result = _analyze_rows(rows)
    assert result["prompt_conditioning_collapsed"] is True
    assert result["winner_agreement"] == 1.0
    assert result["max_score_range"] < SCORE_RANGE_TOLERANCE


def test_detects_prompt_conditioned_score_changes() -> None:
    rows = [
        _row({"ABSTAIN": 10.0, "EFFECT": 8.0}, "EFFECT"),
        _row({"ABSTAIN": 2.0, "EFFECT": 12.0}, "ABSTAIN"),
    ]
    result = _analyze_rows(rows)
    assert result["prompt_conditioning_collapsed"] is False
    assert result["winner_agreement"] == 0.5


def test_rejects_empty_or_inconsistent_rows() -> None:
    with pytest.raises(ValueError):
        _analyze_rows([])
    with pytest.raises(ValueError):
        _analyze_rows([
            _row({"ABSTAIN": 1.0}, "ABSTAIN"),
            _row({"EFFECT": 2.0}, "EFFECT"),
        ])


def test_analyzes_uagi020_report_shape() -> None:
    report = {
        "protocol": "UAGI-020-small-sample-fit-transfer-gate",
        "results": {
            "a": {
                "variant": "a-test",
                "per_seed": [{
                    "seed": 17,
                    "train": {"forced_choice_score_details": [
                        {"label_nll": {"ABSTAIN": 5.0, "EFFECT": 4.0}, "best_label": "EFFECT"},
                        {"label_nll": {"ABSTAIN": 5.0, "EFFECT": 4.0}, "best_label": "EFFECT"},
                    ]},
                    "ood": {"forced_choice_score_details": [
                        {"label_nll": {"ABSTAIN": 1.0, "EFFECT": 8.0}, "best_label": "ABSTAIN"},
                        {"label_nll": {"ABSTAIN": 8.0, "EFFECT": 1.0}, "best_label": "EFFECT"},
                    ]},
                }],
            },
        },
    }
    result = analyze_report(report)
    candidate = result["candidates"]["a"]
    assert candidate["collapsed_seed_split_count"] == 1
    assert candidate["seed_split_count"] == 2


def test_rejects_non_uagi020_input() -> None:
    with pytest.raises(ValueError):
        analyze_report({"protocol": "other", "results": {}})
