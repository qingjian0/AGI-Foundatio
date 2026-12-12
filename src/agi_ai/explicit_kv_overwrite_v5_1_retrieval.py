"""Randomized legal write histories for Candidate C v5.1."""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable

from agi_ai.benchmark import TaskExample
from agi_ai.explicit_kv_retrieval import KEYS, VALUES


def _digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _random_schedule(
    rng: random.Random, fact_count: int, update_count: int, same_key: bool,
) -> tuple[list[tuple[str, int, int | None]], str]:
    """Sample a legal topological ordering; U events follow their target A event."""
    if update_count < 1 or update_count > 4:
        raise ValueError("update_count must be between one and four")
    if same_key:
        targets = [rng.randrange(fact_count)] * update_count
    else:
        if update_count > fact_count:
            raise ValueError("distinct updates cannot exceed fact count")
        targets = rng.sample(range(fact_count), update_count)
    remaining_appends = set(range(fact_count))
    remaining_updates = set(range(update_count))
    appended: set[int] = set()
    events: list[tuple[str, int, int | None]] = []
    while remaining_appends or remaining_updates:
        available: list[tuple[str, int, int | None]] = [
            ("A", index, None) for index in remaining_appends
        ]
        available.extend(
            ("U", index, targets[index])
            for index in remaining_updates if targets[index] in appended
        )
        chosen = rng.choice(available)
        events.append(chosen)
        if chosen[0] == "A":
            remaining_appends.remove(chosen[1])
            appended.add(chosen[1])
        else:
            remaining_updates.remove(chosen[1])
    signature = "|".join(
        f"A{index}" if kind == "A" else f"U{index}->K{target}"
        for kind, index, target in events
    )
    return events, signature


def _signature_pool(
    seed: int, fact_count: int, update_count: int, same_key: bool,
    wanted: int,
) -> list[tuple[list[tuple[str, int, int | None]], str]]:
    rng = random.Random(seed)
    found: dict[str, list[tuple[str, int, int | None]]] = {}
    attempts = 0
    while len(found) < wanted and attempts < wanted * 500:
        events, signature = _random_schedule(
            rng, fact_count, update_count, same_key
        )
        attempts += 1
        if any(
            kind == "U" and position < fact_count
            for position, (kind, _, _) in enumerate(events)
        ):
            found.setdefault(signature, events)
    if len(found) < wanted:
        raise RuntimeError(
            f"could only generate {len(found)}/{wanted} interleaved signatures "
            f"for facts={fact_count}, updates={update_count}"
        )
    pool = list(found.items())
    rng.shuffle(pool)
    return [(events, signature) for signature, events in pool]


def _make_examples(
    seed: int, split: str, fact_count: int, events: list[tuple[str, int, int | None]],
    signature: str, replica: int, same_key: bool,
) -> list[TaskExample]:
    rng = random.Random(seed)
    keys = rng.sample(KEYS, fact_count)
    update_count = sum(kind == "U" for kind, _, _ in events)
    if fact_count + update_count > len(VALUES):
        raise ValueError("initial facts plus updates exceed value alphabet")
    values = rng.sample(VALUES, fact_count + update_count)
    initial = {index: values[index] for index in range(fact_count)}
    final = dict(initial)
    writes: list[tuple[str, str]] = []
    update_value_index = fact_count
    for kind, index, target in events:
        if kind == "A":
            writes.append((keys[index], initial[index]))
        else:
            assert target is not None
            value = values[update_value_index]
            update_value_index += 1
            final[target] = value
            writes.append((keys[target], value))
    updated_indices = {
        target for kind, _, target in events if kind == "U" and target is not None
    }
    update_event_positions = [
        position for position, (kind, _, _) in enumerate(events) if kind == "U"
    ]
    write_text = "".join(
        f"<WRITE><KEY>{key}<VALUE>{value}</WRITE>" for key, value in writes
    )
    map_hash = _digest({keys[index]: value for index, value in final.items()})
    history_hash = _digest(writes)
    schedule_hash = _digest(signature)
    map_id = f"{split}-{fact_count}-{schedule_hash[:12]}-{replica}"
    return [
        TaskExample(
            task="explicit_kv_overwrite_v5_1",
            split=split,
            prompt=f"{write_text}<QUERY>{keys[index]}<ANSWER>",
            target=final[index],
            metadata={
                "map_id": map_id,
                "map_hash": map_hash,
                "history_hash": history_hash,
                "schedule_signature": signature,
                "schedule_hash": schedule_hash,
                "fact_count": str(fact_count),
                "update_count": str(update_count),
                "distinct_updated_key_count": str(len(updated_indices)),
                "updated_keys": json.dumps(sorted(keys[i] for i in updated_indices)),
                "updated_key_positions": json.dumps(sorted(updated_indices)),
                "update_event_positions": json.dumps(update_event_positions),
                "query_key": keys[index],
                "query_type": "updated_key" if index in updated_indices else "untouched_key",
                "query_insertion_index": str(index),
                "same_key_updates": str(same_key).lower(),
            },
        )
        for index in range(fact_count)
    ]


def build_explicit_kv_overwrite_v5_1_splits(
    seed: int,
    fact_counts: Iterable[int] = (4, 8, 16, 32),
    signatures_per_cell: int = 24,
    replicas_per_signature: int = 2,
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Split on complete structural event signatures, then sample independent maps."""
    counts = tuple(fact_counts)
    if not counts or min(counts) < 4:
        raise ValueError("v5.1 fact counts must be >= 4")
    if signatures_per_cell < 4 or replicas_per_signature < 1:
        raise ValueError("need >=4 signatures and >=1 replica")
    train: list[TaskExample] = []
    ood: list[TaskExample] = []
    train_signatures: set[str] = set()
    ood_signatures: set[str] = set()
    train_maps: set[str] = set()
    ood_maps: set[str] = set()
    train_histories: set[str] = set()
    ood_histories: set[str] = set()
    signature_exposure: dict[str, int] = {}

    cell_index = 0
    for fact_count in counts:
        for update_count, same_key in ((1, False), (2, True), (2, False), (4, False)):
            pool = _signature_pool(
                seed + cell_index * 100_003, fact_count, update_count,
                same_key, signatures_per_cell,
            )
            cell_index += 1
            split_at = max(2, int(signatures_per_cell * 0.75))
            for split, selected in (
                ("train", pool[:split_at]), ("ood", pool[split_at:]),
            ):
                for schedule_index, (events, signature) in enumerate(selected):
                    signature_set = train_signatures if split == "train" else ood_signatures
                    signature_set.add(signature)
                    for replica in range(replicas_per_signature):
                        map_seed = (
                            seed + cell_index * 1_000_003
                            + schedule_index * 10_007 + replica * 101
                            + (0 if split == "train" else 70_000_000)
                        )
                        examples = _make_examples(
                            map_seed, split, fact_count, events, signature,
                            replica, same_key,
                        )
                        map_hash = examples[0].metadata["map_hash"]
                        history_hash = examples[0].metadata["history_hash"]
                        map_set = train_maps if split == "train" else ood_maps
                        history_set = train_histories if split == "train" else ood_histories
                        if map_hash in map_set or history_hash in history_set:
                            raise RuntimeError(f"duplicate {split} map/history")
                        map_set.add(map_hash)
                        history_set.add(history_hash)
                        signature_exposure[f"{split}:{signature}"] = (
                            signature_exposure.get(f"{split}:{signature}", 0)
                            + len(examples)
                        )
                        (train if split == "train" else ood).extend(examples)

    if train_signatures & ood_signatures:
        raise RuntimeError("train and OOD canonical schedule signatures overlap")
    if train_maps & ood_maps or train_histories & ood_histories:
        raise RuntimeError("train/OOD map or history hashes overlap")
    return train, ood
