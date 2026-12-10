"""Staged synthetic retrieval curriculum with controlled task difficulty."""
from __future__ import annotations

import random

from agi_ai.benchmark import TaskExample


_STAGE_DISTRACTORS = {0: 0, 1: 2, 2: 8, 3: 8}


def build_retrieval_curriculum(
    seed: int,
    count: int,
    split: str,
    stage: int,
) -> list[TaskExample]:
    """Build prompt-only retrieval examples at one of four increasing difficulty stages.

    Stage 0: one key/value fact.
    Stage 1: the target fact plus two distractors.
    Stage 2: the target fact plus eight distractors, with target position randomized.
    Stage 3: the same fact count, but all facts are shuffled.
    """
    if count < 1:
        raise ValueError("count must be positive")
    if split not in {"train", "ood"}:
        raise ValueError("split must be 'train' or 'ood'")
    if stage not in _STAGE_DISTRACTORS:
        raise ValueError("stage must be one of 0, 1, 2, 3")

    rng = random.Random(seed + (1_000_003 if split == "ood" else 0))
    result: list[TaskExample] = []
    key_offset = 10_000 if split == "ood" else 0
    distractor_count = _STAGE_DISTRACTORS[stage]

    for index in range(count):
        key = f"K{index + key_offset:04d}"
        value = f"V{rng.randrange(100_000, 999_999)}"
        distractors = [
            f"D{n}={rng.randrange(100_000, 999_999)}"
            for n in range(distractor_count)
        ]
        target_fact = f"{key}={value}"
        if stage == 0:
            facts = [target_fact]
        elif stage == 3:
            facts = [target_fact, *distractors]
            rng.shuffle(facts)
        else:
            facts = list(distractors)
            facts.insert(rng.randrange(len(facts) + 1), target_fact)

        prompt = (
            "<FACTS> " + " ; ".join(facts)
            + " <QUERY> retrieve " + key + " <ANSWER>"
        )
        result.append(TaskExample(
            task="delayed_retrieval",
            split=split,
            prompt=prompt,
            target=value,
            metadata={"curriculum_stage": str(stage)},
        ))
    return result
