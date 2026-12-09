from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from scripts.uagi025_candidate_scoring import rank_candidates, score_candidate_nlls


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
    ):
        if text == "prompt ":
            ids = [1, 2, 5]
        elif text == "prompt A\\n":
            # The last prompt token merges with the first answer token.
            ids = [1, 2, 9, 6]
        elif text == "prompt B\\n":
            ids = [1, 2, 5, 4, 6]
        else:
            raise ValueError(f"unexpected tokenization input: {text!r}")
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids])}
        return {"input_ids": ids}


class _Model:
    def eval(self):
        return self

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        logits = torch.zeros((*input_ids.shape, 16), dtype=torch.float32)
        logits[0, 1, 9] = 6.0
        logits[0, 2, 6] = 6.0
        logits[1, 2, 4] = 5.0
        logits[1, 3, 6] = 5.0
        return SimpleNamespace(logits=logits)


def test_score_candidate_nlls_handles_token_merges_at_answer_boundary() -> None:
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
