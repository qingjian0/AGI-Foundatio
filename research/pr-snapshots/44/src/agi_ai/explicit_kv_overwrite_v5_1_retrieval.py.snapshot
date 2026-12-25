"""Randomized, schedule-disjoint latest-write-wins datasets for Candidate C v5.1."""
from __future__ import annotations

import hashlib
import json
import random

from agi_ai.benchmark import TaskExample
from agi_ai.explicit_kv_retrieval import KEYS, VALUES

TRAIN_PROFILES = ("none", "late_single", "interleaved_single", "late_double_same")
OOD_PROFILES = (
    "interleaved_double_same",
    "interleaved_two_keys",
    "interleaved_four_keys",
)


def _digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _signature(events: list[tuple[str, int, int | None]]) -> str:
    parts = []
    for kind, event_index, target_index in events:
        if kind == "A":
            parts.append(f"A{event_index}")
        else:
            parts.append(f"U{event_index}@K{target_index}")
    return "|".join(parts)


def _sample_schedule(
    count: int,
    profile: str,
    rng: random.Random,
    target_indices_override: list[int] | None = None,
) -> list[tuple[str, int, int | None]]:
    """Sample a legal topological event order before sampling key/value bytes."""
    if profile == "none":
        return [("A", index, None) for index in range(count)]

    if profile in {"late_single", "interleaved_single"}:
        target_indices = target_indices_override or [rng.randrange(count)]
    elif profile in {"late_double_same", "interleaved_double_same"}:
        target_indices = target_indices_override or [rng.randrange(count)] * 2
    elif profile == "interleaved_two_keys":
        if count < 2:
            raise ValueError("interleaved_two_keys requires at least two facts")
        target_indices = target_indices_override or rng.sample(range(count), 2)
    elif profile == "interleaved_four_keys":
        if count < 4:
            raise ValueError("interleaved_four_keys requires at least four facts")
        target_indices = target_indices_override or rng.sample(range(count), 4)
    else:
        raise ValueError(f"unknown overwrite profile: {profile}")
    if any(index < 0 or index >= count for index in target_indices):
        raise ValueError("update target index is outside the fact set")
    if (
        profile in {"late_double_same", "interleaved_double_same"}
        and len(set(target_indices)) != 1
    ):
        raise ValueError("same-key double update requires one target key")
    if profile == "interleaved_two_keys" and len(set(target_indices)) != 2:
        raise ValueError("two-key update requires two distinct target keys")
    if profile == "interleaved_four_keys" and len(set(target_indices)) != 4:
        raise ValueError("four-key update requires four distinct target keys")

    if profile.startswith("late_"):
        return (
            [("A", index, None) for index in range(count)]
            + [
                ("U", update_index, target_index)
                for update_index, target_index in enumerate(target_indices)
            ]
        )

    # Randomized topological ordering. Every update must follow the first
    # append of its target key; repeated updates to one key retain their order.
    for _ in range(512):
        remaining_appends = set(range(count))
        remaining_updates = set(range(len(target_indices)))
        written: set[int] = set()
        completed_updates: set[int] = set()
        events: list[tuple[str, int, int | None]] = []

        while remaining_appends or remaining_updates:
            available: list[tuple[str, int, int | None]] = [
                ("A", index, None) for index in sorted(remaining_appends)
            ]
            for update_index in sorted(remaining_updates):
                target_index = target_indices[update_index]
                earlier_same_key = [
                    prior
                    for prior in range(update_index)
                    if target_indices[prior] == target_index
                ]
                if target_index in written and all(
                    prior in completed_updates for prior in earlier_same_key
                ):
                    available.append(("U", update_index, target_index))

            # Force at least one update before the final append in interleaved
            # profiles. If the sampled target is not yet written, retry via
            # another legal append rather than moving an event after the fact.
            updates_already_emitted = any(event[0] == "U" for event in events)
            if not updates_already_emitted and len(remaining_appends) == 1:
                update_options = [event for event in available if event[0] == "U"]
                if update_options:
                    available = update_options

            if not available:
                raise RuntimeError("no legal event remains in schedule construction")

            event = rng.choice(available)
            events.append(event)
            kind, event_index, target_index = event
            if kind == "A":
                remaining_appends.remove(event_index)
                written.add(event_index)
            else:
                remaining_updates.remove(event_index)
                completed_updates.add(event_index)

        append_positions = [
            index for index, event in enumerate(events) if event[0] == "A"
        ]
        update_positions = [
            index for index, event in enumerate(events) if event[0] == "U"
        ]
        if update_positions and min(update_positions) < max(append_positions):
            return events

    raise RuntimeError(f"could not sample an interleaved schedule for {profile}")


def _build_schedule_pool(
    count: int, profile: str, seed: int, pool_size: int
) -> list[list[tuple[str, int, int | None]]]:
    rng = random.Random(seed)
    pool: list[list[tuple[str, int, int | None]]] = []
    signatures: set[str] = set()
    if profile == "none":
        max_pool = 1
    elif profile in {"late_single", "late_double_same", "interleaved_single", "interleaved_double_same"}:
        max_pool = min(pool_size, count)
    else:
        max_pool = min(pool_size, count * 4)
    for pool_index in range(max_pool):
        target_override = None
        if profile in {"late_single", "interleaved_single"}:
            target_override = [(pool_index * max(1, count // max_pool)) % count]
        elif profile in {"late_double_same", "interleaved_double_same"}:
            target = (pool_index * max(1, count // max_pool)) % count
            target_override = [target, target]
        elif profile == "interleaved_two_keys":
            start = (pool_index * max(1, count // max_pool)) % count
            target_override = [start, (start + 1) % count]
        elif profile == "interleaved_four_keys":
            start = (pool_index * max(1, count // max_pool)) % count
            target_override = [(start + offset) % count for offset in range(4)]
        for _attempt in range(2048):
            events = _sample_schedule(count, profile, rng, target_override)
            signature = _signature(events)
            if signature not in signatures:
                signatures.add(signature)
                pool.append(events)
                break
        else:
            # Small fact counts can have fewer legal unique signatures than
            # requested; reusing an existing schedule is explicit and counted.
            if not pool:
                raise RuntimeError("schedule pool is empty")
            break
    return pool


def _make_map(
    rng: random.Random,
    count: int,
    profile: str,
    split: str,
    index: int,
    events: list[tuple[str, int, int | None]],
) -> tuple[list[TaskExample], str, str, str]:
    target_indices = [
        int(target_index)
        for kind, _event_index, target_index in events
        if kind == "U" and target_index is not None
    ]
    if len(target_indices) != sum(kind == "U" for kind, _, _ in events):
        raise RuntimeError("every update event must identify a target key")
    if max([count - 1, *target_indices], default=count - 1) >= len(KEYS):
        raise ValueError("key count exceeds the key alphabet")

    keys = rng.sample(KEYS, count)
    values_needed = count + len(target_indices)
    if values_needed > len(VALUES):
        raise ValueError("fact count plus update events exceeds value alphabet")
    sampled_values = rng.sample(VALUES, values_needed)
    initial_pairs = list(zip(keys, sampled_values[:count], strict=True))
    final_mapping = dict(initial_pairs)

    writes: list[tuple[str, str]] = []
    for kind, event_index, target_index in events:
        if kind == "A":
            writes.append(initial_pairs[event_index])
        else:
            assert target_index is not None
            key = keys[target_index]
            value = sampled_values[count + event_index]
            if key not in {written_key for written_key, _ in writes}:
                raise RuntimeError("overwrite scheduled before its target key was appended")
            writes.append((key, value))
            final_mapping[key] = value

    if len(writes) != len(events):
        raise RuntimeError("write event count does not match schedule")

    write_text = "".join(
        f"<WRITE><KEY>{key}<VALUE>{value}</WRITE>" for key, value in writes
    )
    map_hash = _digest(final_mapping)
    history_hash = _digest(writes)
    signature = _signature(events)
    updated_indices = set(target_indices)
    updated_keys = sorted(keys[position] for position in updated_indices)
    append_event_positions = {
        event_index: position
        for position, (kind, event_index, _target_index) in enumerate(events)
        if kind == "A"
    }
    updated_key_positions = sorted(
        append_event_positions[position] for position in updated_indices
    )
    map_id = f"{split}-{count}-{profile}-{index:04d}"
    examples = [
        TaskExample(
            task="explicit_kv_overwrite_v5_1",
            split=split,
            prompt=f"{write_text}<QUERY>{query_key}<ANSWER>",
            target=final_mapping[query_key],
            metadata={
                "map_id": map_id,
                "map_hash": map_hash,
                "history_hash": history_hash,
                "schedule_signature": signature,
                "unique_fact_count": str(count),
                "write_event_count": str(len(writes)),
                "write_pattern": "".join(kind for kind, _, _ in events),
                "update_profile": profile,
                "update_event_count": str(len(target_indices)),
                "distinct_updated_key_count": str(len(updated_indices)),
                "updated_keys": json.dumps(updated_keys),
                "updated_key_positions": json.dumps(updated_key_positions),
                "query_key": query_key,
                "query_key_position": str(append_event_positions[keys.index(query_key)]),
                "query_type": (
                    "updated_key"
                    if keys.index(query_key) in updated_indices
                    else "untouched_key"
                ),
            },
        )
        for query_key in keys
    ]
    return examples, map_hash, history_hash, signature


def build_explicit_kv_overwrite_v5_1_splits(
    seed: int,
    train_fact_counts: tuple[int, ...] = (2, 4, 8),
    ood_fact_counts: tuple[int, ...] = (2, 4, 8, 16, 32),
    train_maps_per_cell: int = 16,
    ood_maps_per_cell: int = 8,
    schedule_pool_size: int = 4,
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Build disjoint schedule pools, then independent map/value realizations."""
    if not train_fact_counts or not ood_fact_counts:
        raise ValueError("train and OOD fact counts must be non-empty")
    if min((*train_fact_counts, *ood_fact_counts)) < 2:
        raise ValueError("fact counts must be at least two")
    if max((*train_fact_counts, *ood_fact_counts)) + 4 > len(VALUES):
        raise ValueError("fact count plus maximum update count exceeds value alphabet")
    if min(train_maps_per_cell, ood_maps_per_cell, schedule_pool_size) < 1:
        raise ValueError("map counts and schedule pool size must be positive")

    train: list[TaskExample] = []
    ood: list[TaskExample] = []
    train_map_hashes: set[str] = set()
    ood_map_hashes: set[str] = set()
    train_history_hashes: set[str] = set()
    ood_history_hashes: set[str] = set()
    train_signatures: set[str] = set()
    ood_signatures: set[str] = set()

    specifications = (
        (
            "train", train_fact_counts, TRAIN_PROFILES, train_maps_per_cell,
            0, train, train_map_hashes, train_history_hashes, train_signatures,
        ),
        (
            "ood", ood_fact_counts, OOD_PROFILES, ood_maps_per_cell,
            50_000_000, ood, ood_map_hashes, ood_history_hashes, ood_signatures,
        ),
    )
    for (
        split, counts, profiles, maps_per_cell, offset, output,
        map_hashes, history_hashes, signatures,
    ) in specifications:
        for count in counts:
            for profile_index, profile in enumerate(profiles):
                if profile == "interleaved_four_keys" and count < 4:
                    continue
                pool_seed = (
                    seed + offset + count * 1_000_000 + profile_index * 10_000
                )
                pool = _build_schedule_pool(
                    count, profile, pool_seed, schedule_pool_size
                )
                for index in range(maps_per_cell):
                    schedule = pool[index % len(pool)]
                    map_seed = (
                        seed + offset + count * 1_000_000
                        + profile_index * 10_000 + index + 700_000_000
                    )
                    rng = random.Random(map_seed)
                    examples, map_hash, history_hash, signature = _make_map(
                        rng, count, profile, split, index, schedule
                    )
                    if map_hash in map_hashes:
                        raise RuntimeError(f"duplicate {split} final map hash")
                    if history_hash in history_hashes:
                        raise RuntimeError(f"duplicate {split} write-history hash")
                    map_hashes.add(map_hash)
                    history_hashes.add(history_hash)
                    signatures.add(signature)
                    output.extend(examples)

    if train_map_hashes & ood_map_hashes:
        raise RuntimeError("train and OOD final-map hashes overlap")
    if train_history_hashes & ood_history_hashes:
        raise RuntimeError("train and OOD write-history hashes overlap")
    if train_signatures & ood_signatures:
        raise RuntimeError("train and OOD structural schedule signatures overlap")

    return train, ood


def solve_explicit_kv_overwrite_v5_1(example: TaskExample) -> str:
    """Oracle for latest-write-wins maps."""
    if example.task != "explicit_kv_overwrite_v5_1":
        raise ValueError("expected explicit_kv_overwrite_v5_1 task")
    import re

    writes = re.findall(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>", example.prompt)
    query = re.search(r"<QUERY>(.)<ANSWER>$", example.prompt)
    if query is None or not writes:
        raise ValueError("malformed v5.1 overwrite prompt")
    mapping: dict[str, str] = {}
    for key, value in writes:
        mapping[key] = value
    if query.group(1) not in mapping:
        raise ValueError("queried key is absent from memory")
    return mapping[query.group(1)]
