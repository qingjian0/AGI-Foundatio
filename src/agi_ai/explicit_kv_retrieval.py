"""Oracle-verifiable explicit key/value episodic-memory benchmark v2."""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import replace

from agi_ai.benchmark import TaskExample

KEYS = "abcdefghijklmnopqrstuvwxyz0123456789!\"#$%&'()*+,-./:;=?@[]^_`{|}~"
VALUES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!\"#$%&'()*+,-./:;=?@[]^_`{|}~"


def _digest(mapping: dict[str, str]) -> str:
    raw = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _make_map(rng: random.Random, count: int, split: str, index: int):
    if count < 2 or count > min(len(KEYS), len(VALUES)):
        raise ValueError("fact count exceeds unique key/value alphabet")
    keys, values = rng.sample(KEYS, count), rng.sample(VALUES, count)
    mapping = dict(zip(keys, values, strict=True))
    digest = _digest(mapping)
    examples = []
    for query_key in keys:
        facts = list(mapping.items())
        rng.shuffle(facts)
        writes = "".join(
            f"<WRITE><KEY>{key}<VALUE>{value}</WRITE>" for key, value in facts
        )
        examples.append(TaskExample(
            task="explicit_kv_retrieval",
            split=split,
            prompt=f"{writes}<QUERY>{query_key}<ANSWER>",
            target=mapping[query_key],
            metadata={
                "map_id": f"{split}-{count}-{index:04d}",
                "map_hash": digest,
                "fact_count": str(count),
                "query_key": query_key,
            },
        ))
    return examples, digest


def build_explicit_kv_splits(
    seed: int,
    fact_counts: tuple[int, ...] = (2, 4),
    train_maps_per_length: int = 8,
    ood_maps_per_length: int = 4,
    ood_fact_counts: tuple[int, ...] | None = None,
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Build complete-map splits with optional fact-count extrapolation."""
    test_counts = fact_counts if ood_fact_counts is None else ood_fact_counts
    if not fact_counts or min(fact_counts) < 2:
        raise ValueError("fact_counts must be non-empty and >= 2")
    if not test_counts or min(test_counts) < 2:
        raise ValueError("ood_fact_counts must be non-empty and >= 2")
    if max((*fact_counts, *test_counts)) > min(len(KEYS), len(VALUES)):
        raise ValueError("fact count exceeds unique key/value alphabet")
    if train_maps_per_length < 1 or ood_maps_per_length < 1:
        raise ValueError("map counts must be positive")
    train, ood, train_hashes, ood_hashes = [], [], set(), set()
    for split, counts, n_maps, offset, output, hashes in (
        ("train", fact_counts, train_maps_per_length, 0, train, train_hashes),
        ("ood", test_counts, ood_maps_per_length, 10_000_000, ood, ood_hashes),
    ):
        for count in counts:
            for index in range(n_maps):
                rng = random.Random(seed + offset + count * 100_000 + index)
                examples, digest = _make_map(rng, count, split, index)
                if digest in hashes:
                    raise RuntimeError(f"duplicate {split} map hash")
                hashes.add(digest)
                output.extend(examples)
    if train_hashes & ood_hashes:
        raise RuntimeError("train and OOD map hashes overlap")
    return train, ood


def shuffle_bindings(example: TaskExample, seed: int) -> TaskExample:
    """Shuffle values across stored keys and recompute the prompt-derived target."""
    if example.task != "explicit_kv_retrieval":
        raise ValueError("expected explicit_kv_retrieval task")
    facts = re.findall(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>", example.prompt)
    query = re.search(r"<QUERY>(.)<ANSWER>$", example.prompt)
    if query is None or len(facts) < 2:
        raise ValueError("malformed explicit KV prompt")
    keys, values = [x[0] for x in facts], [x[1] for x in facts]
    query_key = query.group(1)
    if query_key not in keys:
        raise ValueError("queried key is absent from memory")
    shuffled = values[:]
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    query_index = keys.index(query_key)
    if shuffled[query_index] == values[query_index]:
        swap_candidates = [
            index for index, value in enumerate(shuffled)
            if value != values[query_index]
        ]
        if not swap_candidates:
            raise ValueError("cannot corrupt queried binding without another value")
        swap_index = rng.choice(swap_candidates)
        shuffled[query_index], shuffled[swap_index] = (
            shuffled[swap_index], shuffled[query_index]
        )
    mapping = dict(zip(keys, shuffled, strict=True))
    prompt = "".join(
        f"<WRITE><KEY>{key}<VALUE>{mapping[key]}</WRITE>" for key in keys
    ) + f"<QUERY>{query.group(1)}<ANSWER>"
    metadata = dict(example.metadata)
    metadata.update(control="shuffled_values", map_hash=_digest(mapping))
    return replace(example, prompt=prompt, target=mapping[query.group(1)], metadata=metadata)
