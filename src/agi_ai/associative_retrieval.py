"""Multi-query associative retrieval with shared maps and context extrapolation."""
from __future__ import annotations

import math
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


def _build_map_examples(
    rng: random.Random,
    fact_count: int,
    map_id: str,
    split: str,
) -> list[TaskExample]:
    """Create one map and one query for every key in that same map."""
    keys = rng.sample(_KEYS, fact_count)
    values = rng.sample(_VALUES, fact_count)
    mapping = dict(zip(keys, values, strict=True))
    examples = []
    for query_key in keys:
        facts = list(mapping.items())
        rng.shuffle(facts)
        query_index = next(i for i, (key, _) in enumerate(facts) if key == query_key)
        prompt = (
            "<FACTS> "
            + ";".join(f"{key}={value}" for key, value in facts)
            + f" <QUERY> {query_key} <ANSWER>"
        )
        examples.append(
            TaskExample(
                task="associative_retrieval",
                split=split,
                prompt=prompt,
                target=mapping[query_key],
                metadata={
                    "fact_count": str(fact_count),
                    "query_index": str(query_index),
                    "query_key": query_key,
                    "query_position_bucket": _position_bucket(query_index, fact_count),
                    "map_id": map_id,
                },
            )
        )
    return examples


def build_associative_retrieval_examples(
    seed: int,
    count: int,
    fact_counts: tuple[int, ...],
    split: str,
) -> list[TaskExample]:
    """Build complete shared-map query groups; count is a per-length target."""
    if count < 1 or not fact_counts or min(fact_counts) < 2 or max(fact_counts) > len(_KEYS):
        raise ValueError("count must be positive and fact_counts must be in [2, 32]")
    if split not in {"train", "ood"}:
        raise ValueError("split must be train or ood")
    rng = random.Random(seed)
    examples: list[TaskExample] = []
    for fact_count in fact_counts:
        map_count = max(1, math.ceil(count / fact_count))
        for map_index in range(map_count):
            map_id = f"{split}-{fact_count}-{map_index:04d}"
            examples.extend(_build_map_examples(rng, fact_count, map_id, split))
    return examples


def build_associative_retrieval_splits(
    seed: int,
    train_count: int = 24,
    eval_count_per_length: int = 32,
) -> tuple[list[TaskExample], dict[int, list[TaskExample]]]:
    """Train on shared maps at 2/4/8 facts; test on unseen 16/24-fact maps.

    Each training map yields one query per key. With the default 24-query
    target, this creates 4 two-fact maps, 2 four-fact maps, and 1 eight-fact
    map (24 queries total). Evaluation uses disjoint map IDs and full query
    coverage, so actual evaluation counts may exceed the requested minimum.
    """
    if train_count < 1 or eval_count_per_length < 1:
        raise ValueError("training and evaluation counts must be positive")
    per_length_target = max(1, train_count // 3)
    train = build_associative_retrieval_examples(
        seed, per_length_target, (2, 4, 8), "train"
    )
    evaluations = {
        length: build_associative_retrieval_examples(
            seed + 10_000 + length,
            eval_count_per_length,
            (length,),
            "ood",
        )
        for length in (16, 24)
    }
    train_map_ids = {item.metadata["map_id"] for item in train}
    eval_map_ids = {
        item.metadata["map_id"]
        for items in evaluations.values()
        for item in items
    }
    if train_map_ids & eval_map_ids:
        raise RuntimeError("training and OOD map IDs must be disjoint")
    return train, evaluations
