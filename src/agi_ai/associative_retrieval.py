"""Multi-fact associative retrieval benchmark with context-length extrapolation."""
from __future__ import annotations

import random

from agi_ai.benchmark import TaskExample

_KEYS = tuple(f"K{i:02d}" for i in range(32))
_VALUES = tuple("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")

def _position_bucket(query_index: int, fact_count: int) -> str:
    fraction = (query_index + 0.5) / fact_count
    if fraction < 1 / 3:
        return "early"
    if fraction < 2 / 3:
        return "middle"
    return "late"

def build_associative_retrieval_examples(seed: int, count: int, fact_counts: tuple[int, ...], split: str) -> list[TaskExample]:
    """Create random key/value maps and query one key from each map."""
    if count < 1 or not fact_counts or min(fact_counts) < 2 or max(fact_counts) > len(_KEYS):
        raise ValueError("count must be positive and fact_counts must be in [2, 32]")
    if split not in {"train", "ood"}:
        raise ValueError("split must be train or ood")
    rng = random.Random(seed)
    examples = []
    for index in range(count):
        fact_count = fact_counts[index % len(fact_counts)]
        keys = rng.sample(_KEYS, fact_count)
        values = rng.sample(_VALUES, fact_count)
        mapping = dict(zip(keys, values, strict=True))
        query_key = rng.choice(keys)
        facts = list(mapping.items())
        rng.shuffle(facts)
        query_index = next(i for i, (key, _) in enumerate(facts) if key == query_key)
        prompt = "<FACTS> " + ";".join(f"{key}={value}" for key, value in facts) + f" <QUERY> {query_key} <ANSWER>"
        examples.append(TaskExample(task="associative_retrieval", split=split, prompt=prompt,
            target=mapping[query_key], metadata={"fact_count": str(fact_count),
            "query_index": str(query_index), "query_key": query_key,
            "query_position_bucket": _position_bucket(query_index, fact_count)}))
    return examples

def build_associative_retrieval_splits(seed: int, train_count: int = 24, eval_count_per_length: int = 32) -> tuple[list[TaskExample], dict[int, list[TaskExample]]]:
    """Train on 2/4/8 facts; evaluate extrapolation at 16/24 facts."""
    train = build_associative_retrieval_examples(seed, train_count, (2, 4, 8), "train")
    evaluations = {length: build_associative_retrieval_examples(seed + 10_000 + length, eval_count_per_length, (length,), "ood") for length in (16, 24)}
    return train, evaluations
