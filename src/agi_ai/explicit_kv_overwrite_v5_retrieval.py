"""Interleaved multi-key overwrite datasets for Candidate C v5."""
from __future__ import annotations

import hashlib
import json
import random

from agi_ai.benchmark import TaskExample
from agi_ai.explicit_kv_retrieval import KEYS, VALUES


TRAIN_PROFILES = ("none", "late_single", "interleaved_single", "late_double_same")
OOD_PROFILES = ("interleaved_double_same", "interleaved_two_keys", "interleaved_four_keys")


def _digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _schedule(profile: str, count: int) -> list[str]:
    if profile == "none":
        return ["A"] * count
    if profile == "late_single":
        return ["A"] * count + ["U"]
    if profile == "interleaved_single":
        return ["A", "U"] + ["A"] * (count - 1)
    if profile == "late_double_same":
        return ["A"] * count + ["U", "U"]
    if profile == "interleaved_double_same":
        return ["A", "U"] + ["A"] * (count - 1) + ["U"]
    if profile == "interleaved_two_keys":
        if count < 2:
            raise ValueError("interleaved_two_keys requires at least two facts")
        return ["A", "U", "A", "U"] + ["A"] * (count - 2)
    if profile == "interleaved_four_keys":
        if count < 4:
            raise ValueError("interleaved_four_keys requires at least four facts")
        return ["A", "U", "A", "U", "A", "U", "A", "U"] + ["A"] * (count - 4)
    raise ValueError(f"unknown overwrite profile: {profile}")


def _updated_key_plan(profile: str, keys: list[str], rng: random.Random) -> list[str]:
    if profile in {"none"}:
        return []
    if profile in {"late_single", "interleaved_single"}:
        return [rng.choice(keys)]
    if profile in {"late_double_same", "interleaved_double_same"}:
        key = rng.choice(keys)
        return [key, key]
    if profile == "interleaved_two_keys":
        return rng.sample(keys, 2)
    if profile == "interleaved_four_keys":
        return rng.sample(keys, 4)
    raise ValueError(f"unknown overwrite profile: {profile}")


def _make_map(
    rng: random.Random, count: int, profile: str, split: str, index: int
) -> tuple[list[TaskExample], str, str]:
    schedule = _schedule(profile, count)
    update_keys = _updated_key_plan(profile, rng.sample(KEYS, count), rng)
    keys = rng.sample(KEYS, count)
    values_needed = count + len(update_keys)
    if values_needed > len(VALUES):
        raise ValueError("fact count plus update events exceeds value alphabet")
    sampled_values = rng.sample(VALUES, values_needed)
    initial_pairs = list(zip(keys, sampled_values[:count], strict=True))
    rng.shuffle(initial_pairs)
    initial_by_key = dict(initial_pairs)
    final_mapping = dict(initial_by_key)
    for key, value in zip(update_keys, sampled_values[count:], strict=True):
        final_mapping[key] = value

    writes: list[tuple[str, str]] = []
    initial_index = 0
    update_index = 0
    for operation in schedule:
        if operation == "A":
            writes.append(initial_pairs[initial_index])
            initial_index += 1
        else:
            key = update_keys[update_index]
            value = sampled_values[count + update_index]
            if key not in {written_key for written_key, _ in writes}:
                raise RuntimeError("overwrite scheduled before its key was initially written")
            writes.append((key, value))
            update_index += 1
    if initial_index != count or update_index != len(update_keys):
        raise RuntimeError("write schedule did not consume all generated events")

    write_text = "".join(
        f"<WRITE><KEY>{key}<VALUE>{value}</WRITE>" for key, value in writes
    )
    map_hash = _digest(final_mapping)
    history_hash = _digest(writes)
    updated_keys = sorted(set(update_keys))
    map_id = f"{split}-{count}-{profile}-{index:04d}"
    examples = [
        TaskExample(
            task="explicit_kv_overwrite_v5",
            split=split,
            prompt=f"{write_text}<QUERY>{query_key}<ANSWER>",
            target=final_mapping[query_key],
            metadata={
                "map_id": map_id,
                "map_hash": map_hash,
                "history_hash": history_hash,
                "unique_fact_count": str(count),
                "write_event_count": str(len(writes)),
                "write_pattern": "".join(schedule),
                "update_profile": profile,
                "update_event_count": str(len(update_keys)),
                "distinct_updated_key_count": str(len(updated_keys)),
                "updated_keys": json.dumps(updated_keys),
                "query_key": query_key,
                "query_type": "updated_key" if query_key in updated_keys else "untouched_key",
            },
        )
        for query_key in keys
    ]
    return examples, map_hash, history_hash


def build_explicit_kv_overwrite_v5_splits(
    seed: int,
    train_fact_counts: tuple[int, ...] = (2, 4, 8),
    ood_fact_counts: tuple[int, ...] = (2, 4, 8, 16, 32),
    train_maps_per_cell: int = 16,
    ood_maps_per_cell: int = 8,
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Build seen train schedules and held-out interleaved OOD schedules."""
    if not train_fact_counts or not ood_fact_counts:
        raise ValueError("train and OOD fact counts must be non-empty")
    if min((*train_fact_counts, *ood_fact_counts)) < 2:
        raise ValueError("fact counts must be at least two")
    if max((*train_fact_counts, *ood_fact_counts)) + 4 > len(VALUES):
        raise ValueError("fact count plus maximum update count exceeds value alphabet")
    if train_maps_per_cell < 1 or ood_maps_per_cell < 1:
        raise ValueError("map counts must be positive")
    if any(n < 4 for n in ood_fact_counts) and "interleaved_four_keys" in OOD_PROFILES:
        # The four-key profile is omitted for counts below four.
        pass

    train: list[TaskExample] = []
    ood: list[TaskExample] = []
    train_map_hashes: set[str] = set()
    ood_map_hashes: set[str] = set()
    train_history_hashes: set[str] = set()
    ood_history_hashes: set[str] = set()

    for split, counts, profiles, maps_per_cell, offset, output, map_hashes, history_hashes in (
        ("train", train_fact_counts, TRAIN_PROFILES, train_maps_per_cell, 0, train, train_map_hashes, train_history_hashes),
        ("ood", ood_fact_counts, OOD_PROFILES, ood_maps_per_cell, 50_000_000, ood, ood_map_hashes, ood_history_hashes),
    ):
        for count in counts:
            for profile_index, profile in enumerate(profiles):
                if profile == "interleaved_four_keys" and count < 4:
                    continue
                for index in range(maps_per_cell):
                    map_seed = seed + offset + count * 1_000_000 + profile_index * 10_000 + index
                    rng = random.Random(map_seed)
                    examples, map_hash, history_hash = _make_map(
                        rng, count, profile, split, index
                    )
                    if map_hash in map_hashes:
                        raise RuntimeError(f"duplicate {split} final map hash")
                    if history_hash in history_hashes:
                        raise RuntimeError(f"duplicate {split} write-history hash")
                    map_hashes.add(map_hash)
                    history_hashes.add(history_hash)
                    output.extend(examples)
    if train_map_hashes & ood_map_hashes:
        raise RuntimeError("train and OOD final-map hashes overlap")
    if train_history_hashes & ood_history_hashes:
        raise RuntimeError("train and OOD write-history hashes overlap")
    return train, ood


def solve_explicit_kv_overwrite_v5(example: TaskExample) -> str:
    """Oracle for latest-write-wins maps."""
    if example.task != "explicit_kv_overwrite_v5":
        raise ValueError("expected explicit_kv_overwrite_v5 task")
    import re

    writes = re.findall(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>", example.prompt)
    query = re.search(r"<QUERY>(.)<ANSWER>$", example.prompt)
    if query is None or not writes:
        raise ValueError("malformed v5 overwrite prompt")
    mapping: dict[str, str] = {}
    for key, value in writes:
        mapping[key] = value
    if query.group(1) not in mapping:
        raise ValueError("queried key is absent from memory")
    return mapping[query.group(1)]
