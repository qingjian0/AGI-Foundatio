"""Shared-map v4 data with content-addressed split isolation."""
from __future__ import annotations

import hashlib
import math
import random

from agi_ai.benchmark import TaskExample

_KEYS = tuple(f"K{i:02d}" for i in range(32))
_VALUES = tuple("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")


def _bucket(index: int, count: int) -> str:
    fraction = (index + 0.5) / count
    if fraction < 1 / 3:
        return "early"
    if fraction < 2 / 3:
        return "middle"
    return "late"


def _map(
    seed: int, count: int, map_id: str, split: str, queries_per_map: int | None = None
) -> list[TaskExample]:
    rng = random.Random(seed)
    keys = rng.sample(_KEYS, count)
    values = rng.sample(_VALUES, count)
    mapping = dict(zip(keys, values, strict=True))
    canonical = "\n".join(f"{key}={mapping[key]}" for key in sorted(mapping))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    query_keys = keys if queries_per_map is None else rng.sample(
        keys, min(queries_per_map, count)
    )
    result = []
    for query_key in query_keys:
        facts = list(mapping.items())
        rng.shuffle(facts)
        position = next(i for i, (key, _) in enumerate(facts) if key == query_key)
        prompt = (
            "<FACTS> " + ";".join(f"{key}={value}" for key, value in facts)
            + f" <QUERY> {query_key} <ANSWER>"
        )
        result.append(TaskExample(
            task="associative_retrieval",
            split=split,
            prompt=prompt,
            target=mapping[query_key],
            metadata={
                "fact_count": str(count),
                "query_index": str(position),
                "query_key": query_key,
                "query_position_bucket": _bucket(position, count),
                "map_id": map_id,
                "map_sha256": digest,
            },
        ))
    return result


def build_associative_retrieval_splits_v4(
    seed: int,
    train_count_per_length: int = 8,
    ood_maps_per_length: int = 64,
    ood_queries_per_map: int = 8,
) -> tuple[list[TaskExample], dict[int, list[TaskExample]]]:
    """Build train maps at 2/4/8 facts and independent OOD maps at 16/24."""
    if min(train_count_per_length, ood_maps_per_length, ood_queries_per_map) < 1:
        raise ValueError("sample, map, and per-map query counts must be positive")
    train: list[TaskExample] = []
    for length in (2, 4, 8):
        map_count = max(1, math.ceil(train_count_per_length / length))
        for index in range(map_count):
            train.extend(_map(
                seed + length * 100_003 + index,
                length,
                f"train-{length}-{index:04d}",
                "train",
            ))
    evaluations: dict[int, list[TaskExample]] = {}
    for length in (16, 24):
        examples: list[TaskExample] = []
        for index in range(ood_maps_per_length):
            examples.extend(_map(
                seed + 1_000_003 + length * 10_007 + index,
                length,
                f"ood-{length}-{index:04d}",
                "ood",
                ood_queries_per_map,
            ))
        evaluations[length] = examples
    train_hashes = {item.metadata["map_sha256"] for item in train}
    eval_hashes = {
        item.metadata["map_sha256"]
        for group in evaluations.values()
        for item in group
    }
    if train_hashes & eval_hashes:
        raise RuntimeError("training and OOD map contents overlap")
    return train, evaluations
