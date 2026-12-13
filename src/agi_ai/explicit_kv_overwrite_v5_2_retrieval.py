"""Composable two-byte key benchmark for Candidate C v5.2.

The main OOD split holds out key pairs while preserving marginal exposure to every
byte component in both train and OOD. Values remain one byte to isolate address
composition from value decoding.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable

from agi_ai.benchmark import TaskExample

KEY_COMPONENTS = tuple(range(0x20, 0x60))  # 64 printable byte IDs
VALUE_ALPHABET = tuple(range(0x20, 0x7F))
WRITE_RE = re.compile(
    r"<WRITE><KEY>([0-9a-f]{4})<VALUE>([0-9a-f]{2})</WRITE>"
)
QUERY_RE = re.compile(r"<QUERY>([0-9a-f]{4})<ANSWER>$")


def _digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def encode_key_hex(key: tuple[int, int]) -> str:
    if len(key) != 2 or any(byte not in KEY_COMPONENTS for byte in key):
        raise ValueError("key must contain two allowed byte components")
    return f"{key[0]:02x}{key[1]:02x}"


def decode_key_hex(value: str) -> tuple[int, int]:
    if not re.fullmatch(r"[0-9a-f]{4}", value):
        raise ValueError("composite key must be exactly four lowercase hex digits")
    raw = bytes.fromhex(value)
    key = (raw[0], raw[1])
    if any(byte not in KEY_COMPONENTS for byte in key):
        raise ValueError("composite key contains a byte outside the fixed alphabet")
    return key


def parse_v5_2_prompt(prompt: str) -> tuple[list[tuple[tuple[int, int], int]], tuple[int, int]]:
    writes = WRITE_RE.findall(prompt)
    query = QUERY_RE.search(prompt)
    if query is None or not writes:
        raise ValueError("malformed v5.2 prompt")
    parsed = [
        (decode_key_hex(key_hex), int(value_hex, 16))
        for key_hex, value_hex in writes
    ]
    query_key = decode_key_hex(query.group(1))
    return parsed, query_key


def _key_pair_partition(seed: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Create a seeded random 75/25 pair split with full marginal byte coverage."""
    all_pairs = [
        (first, second)
        for first in KEY_COMPONENTS
        for second in KEY_COMPONENTS
    ]
    expected_components = set(KEY_COMPONENTS)
    split_index = len(all_pairs) // 4
    for attempt in range(10_000):
        shuffled = all_pairs.copy()
        random.Random(seed + attempt).shuffle(shuffled)
        ood_pairs = shuffled[:split_index]
        train_pairs = shuffled[split_index:]
        if all(
            {pair[position] for pair in pairs} == expected_components
            for pairs in (train_pairs, ood_pairs)
            for position in (0, 1)
        ):
            return train_pairs, ood_pairs
    raise RuntimeError("could not create a pair-disjoint split with full byte coverage")


def _coverage_key_pairs(
    train_pool: list[tuple[int, int]], seed: int
) -> list[tuple[int, int]]:
    """Find a deterministic perfect matching using training pairs only."""
    rng = random.Random(seed)
    adjacency = {
        first: [second for left, second in train_pool if left == first]
        for first in KEY_COMPONENTS
    }
    for neighbors in adjacency.values():
        rng.shuffle(neighbors)
    first_order = list(KEY_COMPONENTS)
    rng.shuffle(first_order)
    matched_first_by_second: dict[int, int] = {}

    def augment(first: int, visited: set[int]) -> bool:
        for second in adjacency[first]:
            if second in visited:
                continue
            visited.add(second)
            previous = matched_first_by_second.get(second)
            if previous is None or augment(previous, visited):
                matched_first_by_second[second] = first
                return True
        return False

    for first in first_order:
        if not augment(first, set()):
            raise RuntimeError("training key-pair graph has no 64-component perfect matching")
    pairs = sorted(
        (first, second) for second, first in matched_first_by_second.items()
    )
    if len(pairs) != len(KEY_COMPONENTS):
        raise RuntimeError("training key-pair matching does not cover all 64 components")
    if not set(pairs).issubset(set(train_pool)):
        raise RuntimeError("coverage key pair escaped the training partition")
    return pairs


def _random_schedule(
    rng: random.Random,
    fact_count: int,
    update_count: int,
    same_key: bool,
) -> tuple[list[tuple[str, int, int | None]], str]:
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
            for index in remaining_updates
            if targets[index] in appended
        )
        event = rng.choice(available)
        events.append(event)
        if event[0] == "A":
            remaining_appends.remove(event[1])
            appended.add(event[1])
        else:
            remaining_updates.remove(event[1])
    signature = (
        f"facts={fact_count};updates={update_count};same={int(same_key)};"
        + "|".join(
            f"A{index}" if kind == "A" else f"U{index}->K{target}"
            for kind, index, target in events
        )
    )
    return events, signature


def _signature_pool(
    seed: int,
    fact_count: int,
    update_count: int,
    same_key: bool,
    wanted: int,
) -> list[tuple[list[tuple[str, int, int | None]], str]]:
    rng = random.Random(seed)
    found: dict[str, list[tuple[str, int, int | None]]] = {}
    attempts = 0
    while len(found) < wanted and attempts < wanted * 1000:
        events, signature = _random_schedule(
            rng, fact_count, update_count, same_key
        )
        attempts += 1
        last_append = max(
            index for index, event in enumerate(events) if event[0] == "A"
        )
        if any(
            event[0] == "U" and index < last_append
            for index, event in enumerate(events)
        ):
            found.setdefault(signature, events)
    if len(found) < wanted:
        raise RuntimeError(
            f"could only generate {len(found)}/{wanted} interleaved schedules"
        )
    result = list(found.items())
    rng.shuffle(result)
    return [(events, signature) for signature, events in result]


def _make_examples(
    seed: int,
    split: str,
    fact_count: int,
    events: list[tuple[str, int, int | None]],
    signature: str,
    replica: int,
    key_pool: list[tuple[int, int]],
) -> list[TaskExample]:
    rng = random.Random(seed)
    keys = rng.sample(key_pool, fact_count)
    update_count = sum(kind == "U" for kind, _, _ in events)
    value_count = fact_count + update_count
    if value_count > len(VALUE_ALPHABET):
        raise ValueError("initial facts plus updates exceed value alphabet")
    values = rng.sample(VALUE_ALPHABET, value_count)
    initial = {index: values[index] for index in range(fact_count)}
    final = dict(initial)
    writes: list[tuple[tuple[int, int], int]] = []
    update_value_index = fact_count
    for kind, index, target in events:
        if kind == "A":
            writes.append((keys[index], initial[index]))
        else:
            if target is None:
                raise RuntimeError("update event is missing its target")
            value = values[update_value_index]
            update_value_index += 1
            final[target] = value
            writes.append((keys[target], value))

    updated_indices = {
        target for kind, _, target in events
        if kind == "U" and target is not None
    }
    same_key = update_count > len(updated_indices)
    update_event_positions = [
        position for position, (kind, _, _) in enumerate(events)
        if kind == "U"
    ]
    write_text = "".join(
        f"<WRITE><KEY>{encode_key_hex(key)}<VALUE>{value:02x}</WRITE>"
        for key, value in writes
    )
    final_map = [
        (encode_key_hex(keys[index]), final[index])
        for index in range(fact_count)
    ]
    map_hash = _digest(sorted(final_map))
    history_hash = _digest(
        [(encode_key_hex(key), value) for key, value in writes]
    )
    schedule_hash = _digest(signature)
    map_id = f"{split}-{fact_count}-{schedule_hash[:12]}-{replica}"
    map_pairs = json.dumps(sorted(encode_key_hex(key) for key in keys))
    return [
        TaskExample(
            task="explicit_kv_overwrite_v5_2",
            split=split,
            prompt=(
                f"{write_text}<QUERY>{encode_key_hex(keys[index])}<ANSWER>"
            ),
            target=chr(final[index]),
            metadata={
                "map_id": map_id,
                "map_hash": map_hash,
                "history_hash": history_hash,
                "schedule_signature": signature,
                "schedule_hash": schedule_hash,
                "fact_count": str(fact_count),
                "update_count": str(update_count),
                "distinct_updated_key_count": str(len(updated_indices)),
                "updated_key_positions": json.dumps(sorted(updated_indices)),
                "update_event_positions": json.dumps(update_event_positions),
                "query_key_hex": encode_key_hex(keys[index]),
                "query_type": (
                    "updated_key" if index in updated_indices else "untouched_key"
                ),
                "query_insertion_index": str(index),
                "same_key_updates": str(same_key).lower(),
                "key_pair_split": (
                    "seen_components_unseen_pairs" if split == "ood"
                    else "seen_training_pairs"
                ),
                "map_key_pairs": map_pairs,
            },
        )
        for index in range(fact_count)
    ]


def build_explicit_kv_overwrite_v5_2_splits(
    seed: int,
    fact_counts: Iterable[int] = (4, 8, 16, 32, 64),
    signatures_per_cell: int = 4,
    replicas_per_signature: int = 1,
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Build pair-disjoint compositional-key train/OOD maps with matched histories."""
    counts = tuple(fact_counts)
    if not counts or min(counts) < 4 or max(counts) > 64:
        raise ValueError("v5.2 fact counts must be between 4 and 64")
    if signatures_per_cell < 4 or replicas_per_signature < 1:
        raise ValueError("need >=4 schedules and >=1 replica")
    train_pool, ood_pool = _key_pair_partition(seed)
    train: list[TaskExample] = []
    ood: list[TaskExample] = []
    train_signatures: set[str] = set()
    ood_signatures: set[str] = set()
    train_maps: set[str] = set()
    ood_maps: set[str] = set()
    train_histories: set[str] = set()
    ood_histories: set[str] = set()
    used_train_pairs: set[tuple[int, int]] = set()
    used_ood_pairs: set[tuple[int, int]] = set()

    cell_index = 0
    for fact_count in counts:
        for update_count, same_key in (
            (1, False), (2, True), (2, False), (4, False)
        ):
            pool = _signature_pool(
                seed + cell_index * 100_003,
                fact_count,
                update_count,
                same_key,
                signatures_per_cell,
            )
            split_at = max(2, int(signatures_per_cell * 0.75))
            cell_index += 1
            for split_name, selected, key_pool in (
                ("train", pool[:split_at], train_pool),
                ("ood", pool[split_at:], ood_pool),
            ):
                for schedule_index, (events, signature) in enumerate(selected):
                    signature_set = (
                        train_signatures if split_name == "train"
                        else ood_signatures
                    )
                    signature_set.add(signature)
                    for replica in range(replicas_per_signature):
                        map_seed = (
                            seed + cell_index * 1_000_003
                            + schedule_index * 10_007 + replica * 101
                            + (0 if split_name == "train" else 70_000_000)
                        )
                        examples = _make_examples(
                            map_seed,
                            split_name,
                            fact_count,
                            events,
                            signature,
                            replica,
                            key_pool,
                        )
                        first = examples[0].metadata
                        map_hash = first["map_hash"]
                        history_hash = first["history_hash"]
                        map_set = train_maps if split_name == "train" else ood_maps
                        history_set = (
                            train_histories if split_name == "train"
                            else ood_histories
                        )
                        pair_set = (
                            used_train_pairs if split_name == "train"
                            else used_ood_pairs
                        )
                        if map_hash in map_set or history_hash in history_set:
                            raise RuntimeError(f"duplicate {split_name} map/history")
                        map_set.add(map_hash)
                        history_set.add(history_hash)
                        pair_set.update(
                            decode_key_hex(value)
                            for value in json.loads(first["map_key_pairs"])
                        )
                        (train if split_name == "train" else ood).extend(examples)

    current_train_components_by_position = [
        {pair[position] for pair in used_train_pairs}
        for position in (0, 1)
    ]
    if any(values != set(KEY_COMPONENTS) for values in current_train_components_by_position):
        coverage_pairs = _coverage_key_pairs(
            train_pool, seed + 900_001
        )
        coverage_signature = (
            f"facts=64;updates=0;component-coverage;split=train;seed={seed + 900_001}"
        )
        coverage_events = [("A", index, None) for index in range(64)]
        coverage_examples = _make_examples(
            seed + 900_001,
            "train",
            64,
            coverage_events,
            coverage_signature,
            0,
            coverage_pairs,
        )
        coverage_meta = coverage_examples[0].metadata
        train.extend(coverage_examples)
        train_signatures.add(coverage_signature)
        train_maps.add(coverage_meta["map_hash"])
        train_histories.add(coverage_meta["history_hash"])
        used_train_pairs.update(coverage_pairs)

    current_ood_components_by_position = [
        {pair[position] for pair in used_ood_pairs}
        for position in (0, 1)
    ]
    if any(values != set(KEY_COMPONENTS) for values in current_ood_components_by_position):
        coverage_pairs = _coverage_key_pairs(
            ood_pool, seed + 900_002
        )
        coverage_signature = (
            f"facts=64;updates=0;component-coverage;split=ood;seed={seed + 900_002}"
        )
        coverage_events = [("A", index, None) for index in range(64)]
        coverage_examples = _make_examples(
            seed + 900_002,
            "ood",
            64,
            coverage_events,
            coverage_signature,
            0,
            coverage_pairs,
        )
        coverage_meta = coverage_examples[0].metadata
        ood.extend(coverage_examples)
        ood_signatures.add(coverage_signature)
        ood_maps.add(coverage_meta["map_hash"])
        ood_histories.add(coverage_meta["history_hash"])
        used_ood_pairs.update(coverage_pairs)

    expected_components = set(KEY_COMPONENTS)
    train_components_by_position = [
        {pair[position] for pair in used_train_pairs}
        for position in (0, 1)
    ]
    ood_components_by_position = [
        {pair[position] for pair in used_ood_pairs}
        for position in (0, 1)
    ]
    if any(values != expected_components for values in train_components_by_position):
        raise RuntimeError("training maps do not expose every byte at each key position")
    if any(values != expected_components for values in ood_components_by_position):
        raise RuntimeError("OOD maps do not expose every byte at each key position")
    if train_signatures & ood_signatures:
        raise RuntimeError("train and OOD schedule signatures overlap")
    if train_maps & ood_maps or train_histories & ood_histories:
        raise RuntimeError("train/OOD map or history hashes overlap")
    if used_train_pairs & used_ood_pairs:
        raise RuntimeError("train/OOD complete key-pair sets overlap")
    return train, ood
