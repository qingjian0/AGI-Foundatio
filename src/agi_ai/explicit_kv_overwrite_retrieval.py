"""Oracle-verifiable explicit KV maps with repeated-key latest-write semantics."""
from __future__ import annotations

import hashlib
import json
import random
import re

from agi_ai.benchmark import TaskExample
from agi_ai.explicit_kv_retrieval import KEYS, VALUES


def _digest(mapping: dict[str, str]) -> str:
    raw = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def solve_overwrite_example(example: TaskExample) -> str:
    """Solve the prompt using latest-write-wins semantics only."""
    if example.task != "explicit_kv_overwrite":
        raise ValueError("expected explicit_kv_overwrite task")
    facts = re.findall(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>", example.prompt)
    query = re.search(r"<QUERY>(.)<ANSWER>$", example.prompt)
    if query is None or not facts:
        raise ValueError("malformed explicit KV overwrite prompt")
    mapping: dict[str, str] = {}
    for key, value in facts:
        mapping[key] = value
    if query.group(1) not in mapping:
        raise ValueError("queried key is absent from memory")
    return mapping[query.group(1)]


def _make_map(rng: random.Random, count: int, split: str, index: int):
    if count < 2 or count + 2 > min(len(KEYS), len(VALUES)):
        raise ValueError("fact count exceeds available unique symbols and overwrite values")
    keys = rng.sample(KEYS, count)
    sampled_values = rng.sample(VALUES, count + 2)
    initial = dict(zip(keys, sampled_values[:count], strict=True))
    writes = list(initial.items())
    rng.shuffle(writes)
    overwritten_key = rng.choice(keys)
    writes.extend(
        [
            (overwritten_key, sampled_values[count]),
            (overwritten_key, sampled_values[count + 1]),
        ]
    )
    final_mapping = dict(initial)
    final_mapping[overwritten_key] = sampled_values[count + 1]
    map_hash = _digest(final_mapping)
    write_text = "".join(
        f"<WRITE><KEY>{key}<VALUE>{value}</WRITE>" for key, value in writes
    )
    examples = [
        TaskExample(
            task="explicit_kv_overwrite",
            split=split,
            prompt=f"{write_text}<QUERY>{query_key}<ANSWER>",
            target=final_mapping[query_key],
            metadata={
                "map_id": f"{split}-{count}-{index:04d}",
                "map_hash": map_hash,
                "unique_fact_count": str(count),
                "write_event_count": str(len(writes)),
                "query_key": query_key,
                "overwritten_key": overwritten_key,
                "overwrite_updates": "2",
            },
        )
        for query_key in keys
    ]
    return examples, map_hash


def build_explicit_kv_overwrite_splits(
    seed: int,
    train_fact_counts: tuple[int, ...] = (2, 4, 8),
    train_maps_per_length: int = 8,
    ood_maps_per_length: int = 4,
    ood_fact_counts: tuple[int, ...] = (2, 4, 8, 16, 32),
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Build disjoint maps with two repeated writes to one key per map."""
    if not train_fact_counts or not ood_fact_counts:
        raise ValueError("train and OOD fact counts must be non-empty")
    if min((*train_fact_counts, *ood_fact_counts)) < 2:
        raise ValueError("fact counts must be at least two")
    if max((*train_fact_counts, *ood_fact_counts)) + 2 > min(len(KEYS), len(VALUES)):
        raise ValueError("fact count exceeds available unique symbols and overwrite values")
    if train_maps_per_length < 1 or ood_maps_per_length < 1:
        raise ValueError("map counts must be positive")

    train: list[TaskExample] = []
    ood: list[TaskExample] = []
    train_hashes: set[str] = set()
    ood_hashes: set[str] = set()
    for split, counts, map_count, offset, output, hashes in (
        ("train", train_fact_counts, train_maps_per_length, 0, train, train_hashes),
        ("ood", ood_fact_counts, ood_maps_per_length, 10_000_000, ood, ood_hashes),
    ):
        for count in counts:
            for index in range(map_count):
                rng = random.Random(seed + offset + count * 100_000 + index)
                examples, digest = _make_map(rng, count, split, index)
                if digest in hashes:
                    raise RuntimeError(f"duplicate {split} map hash")
                hashes.add(digest)
                output.extend(examples)
    if train_hashes & ood_hashes:
        raise RuntimeError("train and OOD map hashes overlap")
    return train, ood
