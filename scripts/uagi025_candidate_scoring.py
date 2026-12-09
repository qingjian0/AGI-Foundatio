"""Teacher-forced candidate likelihood scoring for UAGI-025."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def score_candidate_nlls(
    model: Any,
    tokenizer: Any,
    prompt: str,
    candidates: Sequence[str],
    device: Any,
) -> list[float]:
    """Return mean next-token NLL per candidate, lower being more likely."""
    import torch
    import torch.nn.functional as F

    if not candidates:
        raise ValueError("at least one candidate is required")
    base_prefix_ids = tokenizer(
        prompt + " ", return_tensors="pt"
    )["input_ids"][0].tolist()
    if not base_prefix_ids:
        raise ValueError("prompt must tokenize to at least one token")

    candidate_contexts = []
    candidate_ids = []
    for candidate in candidates:
        full_ids = tokenizer(
            prompt + " " + candidate + "\\n", return_tensors="pt"
        )["input_ids"][0].tolist()
        common_prefix_length = 0
        for prefix_token, full_token in zip(base_prefix_ids, full_ids):
            if prefix_token != full_token:
                break
            common_prefix_length += 1
        if common_prefix_length == 0:
            raise ValueError("tokenizer produced no shared prompt prefix")
        continuation_ids = full_ids[common_prefix_length:]
        if not continuation_ids:
            raise ValueError("every candidate must tokenize to at least one token")
        candidate_contexts.append(full_ids[:common_prefix_length])
        candidate_ids.append(continuation_ids)

    sequences = [
        context_ids + target_ids[:-1]
        for context_ids, target_ids in zip(candidate_contexts, candidate_ids)
    ]
    max_length = max(len(sequence) for sequence in sequences)
    model_config = getattr(model, "config", None)
    context_limit = (
        getattr(model_config, "max_position_embeddings", None)
        or getattr(model_config, "n_positions", None)
    )
    if context_limit and max_length > context_limit:
        raise ValueError(
            f"prompt plus candidate exceeds model context limit: {max_length} > {context_limit}"
        )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    input_ids = torch.full(
        (len(sequences), max_length), int(pad_id), dtype=torch.long, device=device
    )
    attention_mask = torch.zeros_like(input_ids)
    for index, sequence in enumerate(sequences):
        input_ids[index, :len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=device)
        attention_mask[index, :len(sequence)] = 1

    model.eval()
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    scores = []
    for index, (context_ids, target_ids) in enumerate(zip(candidate_contexts, candidate_ids)):
        context_length = len(context_ids)
        positions = torch.arange(
            context_length - 1,
            context_length + len(target_ids) - 1,
            dtype=torch.long,
            device=logits.device,
        )
        target = torch.tensor(target_ids, dtype=torch.long, device=logits.device)
        candidate_logits = logits[index].index_select(0, positions)
        nll = F.cross_entropy(candidate_logits.float(), target, reduction="mean")
        scores.append(float(nll.item()))
    return scores


def rank_candidates(
    candidates: Sequence[str],
    nlls: Sequence[float],
    valid_answers: set[str],
) -> dict[str, Any]:
    """Rank candidates by mean NLL and score against the task's valid answer set."""
    if not candidates or len(candidates) != len(nlls):
        raise ValueError("candidates and NLL scores must have the same non-zero length")
    if not valid_answers or not valid_answers.issubset(set(candidates)):
        raise ValueError("valid_answers must be a non-empty subset of candidates")
    best_index = min(range(len(candidates)), key=lambda index: nlls[index])
    valid_nll = min(nll for candidate, nll in zip(candidates, nlls) if candidate in valid_answers)
    rank = 1 + sum(nll < valid_nll for nll in nlls)
    invalid_nlls = [
        nll for candidate, nll in zip(candidates, nlls)
        if candidate not in valid_answers
    ]
    margin = min(invalid_nlls) - valid_nll if invalid_nlls else None
    return {
        "ranked_prediction": candidates[best_index],
        "ranking_correct": candidates[best_index] in valid_answers,
        "best_valid_rank": rank,
        "best_valid_nll": valid_nll,
        "best_invalid_margin": margin,
    }
