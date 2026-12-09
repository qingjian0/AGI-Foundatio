from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from scripts.uagi025_candidate_scoring import rank_candidates, score_candidate_nlls


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = True):
        if text == "prompt":
            return {"input_ids": torch.tensor([[1, 2]])}
        token = 3 if text.startswith("A") else 4
        return {"input_ids": [token]}


class _Model:
    def eval(self):
        return self

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        logits = torch.zeros((*input_ids.shape, 8), dtype=torch.float32)
        logits[:, 1, 3] = 5.0
        logits[:, 1, 4] = 1.0
        return SimpleNamespace(logits=logits)


def test_score_candidate_nlls_scores_teacher_forced_next_tokens() -> None:
    scores = score_candidate_nlls(
        _Model(), _Tokenizer(), "prompt", ["A", "B"], torch.device("cpu")
    )
    assert len(scores) == 2
    assert scores[0] < scores[1]


def test_rank_candidates_marks_valid_answer_and_margin() -> None:
    report = rank_candidates(["wrong", "right", "other"], [2.0, 0.5, 3.0], {"right"})
    assert report["ranked_prediction"] == "right"
    assert report["ranking_correct"] is True
    assert report["best_valid_rank"] == 1
    assert report["best_invalid_margin"] == pytest.approx(1.5)


def test_rank_candidates_rejects_missing_valid_answer() -> None:
    with pytest.raises(ValueError, match="subset"):
        rank_candidates(["a", "b"], [1.0, 2.0], {"c"})
