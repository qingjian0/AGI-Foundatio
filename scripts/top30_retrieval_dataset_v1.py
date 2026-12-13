"""Deterministic, leakage-audited retrieval data for the Top-30 matrix.

Every candidate receives byte-identical examples for a given seed. The task is
autoregressive exact retrieval, not a symbolic lookup and not an AGI score.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Any

FACT_COUNTS = (4, 8, 12, 16, 24, 32)
VALUE_POOL = (
    "0001", "123456", "A7", "B_2", "東京", "猫42", "Ω9", "naïve",
    "x-17", "000000", "alpha", "42beta", "Δ3", "終端", "qwerty", "Z9",
)


@dataclass(frozen=True)
class RetrievalExample:
    sample_id: str
    split: str
    prompt: str
    target: str
    metadata: dict[str, str]

    @property
    def task(self) -> str:
        return "retrieval"


def _pair_hash(key: str, value: str) -> str:
    return hashlib.sha256(f"{key}={value}".encode("utf-8")).hexdigest()


def parse_prompt(prompt: str) -> tuple[list[tuple[str, str]], str]:
    if prompt.startswith("F:") and prompt.endswith(" <A>"):
        body = prompt[2:-4]
        if ";Q=" not in body:
            raise ValueError("canonical prompt is missing query separator")
        facts_text, query_key = body.rsplit(";Q=", 1)
    elif prompt.startswith("FACTS[") and prompt.endswith(" <A>"):
        body = prompt[6:-4]
        if "] QUERY[" not in body or not body.endswith("]"):
            raise ValueError("alternate prompt is malformed")
        facts_text, query_key = body[:-1].split("] QUERY[", 1)
    else:
        raise ValueError("unsupported retrieval prompt")
    facts = []
    for item in facts_text.split(";"):
        if "=" not in item:
            raise ValueError("fact missing key/value separator")
        key, value = item.split("=", 1)
        if not key or not value:
            raise ValueError("fact key/value must be non-empty")
        facts.append((key, value))
    keys = [key for key, _ in facts]
    if not facts or not query_key or len(keys) != len(set(keys)):
        raise ValueError("facts must be non-empty with unique keys and a query")
    return facts, query_key


def _build_bank(seed: int, keys: list[str], half: tuple[int, int] | None = None) -> dict[str, list[str]]:
    rng = random.Random(seed)
    bank: dict[str, list[str]] = {}
    for index, key in enumerate(keys):
        values = list(VALUE_POOL)
        shift = index % len(values)
        values = values[shift:] + values[:shift]
        if half is not None:
            values = values[half[0]:half[1]]
        rng.shuffle(values)
        bank[key] = values
    return bank


def _build_rows(
    split: str,
    bank: dict[str, list[str]],
    seed: int,
    examples_per_fact_count: int,
    alternate: bool = False,
) -> list[RetrievalExample]:
    rng = random.Random(seed)
    key_order = sorted(bank)
    cursor = 0
    serial = 0
    rows = []
    for fact_count in FACT_COUNTS:
        for _ in range(examples_per_fact_count):
            keys: list[str] = []
            while len(keys) < fact_count:
                key = key_order[cursor % len(key_order)]
                cursor += 1
                if key not in keys and bank[key]:
                    keys.append(key)
            facts = [(key, rng.choice(bank[key])) for key in keys]
            for key, value in facts:
                bank[key].remove(value)
            target_index = rng.randrange(fact_count)
            target_key, target_value = facts[target_index]
            fact_text = ";".join(f"{key}={value}" for key, value in facts)
            prompt = (
                f"FACTS[{fact_text}] QUERY[{target_key}] <A>"
                if alternate else f"F:{fact_text};Q={target_key} <A>"
            )
            rows.append(RetrievalExample(
                sample_id=f"{split}-{serial:04d}",
                split=split,
                prompt=prompt,
                target=f"P{target_index:02X}V{target_value}",
                metadata={
                    "fact_count": str(fact_count),
                    "target_index": str(target_index),
                    "target_key": target_key,
                    "target_value": target_value,
                    "answerable": "true",
                    "format": "alternate" if alternate else "canonical",
                    "assignment_hashes": ",".join(_pair_hash(k, v) for k, v in facts),
                },
            ))
            serial += 1
    return rows


def _allocate_absent_keys(
    rows: list[RetrievalExample],
    candidates: list[str],
    seed: int,
) -> list[str]:
    """Assign unique absent keys by bipartite matching within the known fact vocabulary."""
    rng = random.Random(seed)
    candidate_order = list(candidates)
    rng.shuffle(candidate_order)
    options: dict[int, list[str]] = {}
    for index, row in enumerate(rows):
        facts, _ = parse_prompt(row.prompt)
        present = {key for key, _ in facts}
        options[index] = [key for key in candidate_order if key not in present]
        if not options[index]:
            raise ValueError(f"no absent candidate key for {row.sample_id}")

    key_to_row: dict[str, int] = {}

    def augment(row_index: int, visited: set[str]) -> bool:
        for key in options[row_index]:
            if key in visited:
                continue
            visited.add(key)
            previous = key_to_row.get(key)
            if previous is None or augment(previous, visited):
                key_to_row[key] = row_index
                return True
        return False

    order = sorted(options, key=lambda index: (len(options[index]), index))
    for row_index in order:
        if not augment(row_index, set()):
            raise ValueError("could not allocate unique absent keys to all examples")
    assigned: list[str | None] = [None] * len(rows)
    for key, row_index in key_to_row.items():
        assigned[row_index] = key
    if any(key is None for key in assigned):
        raise AssertionError("absent-key matching left an example unassigned")
    return [str(key) for key in assigned]


def _unknown_rows(
    rows: list[RetrievalExample],
    absent_keys: list[str],
    split: str,
) -> list[RetrievalExample]:
    if len(rows) != len(absent_keys):
        raise ValueError("unknown-key allocation must align one-to-one with source rows")
    result = []
    for row, absent_key in zip(rows, absent_keys, strict=True):
        facts, _ = parse_prompt(row.prompt)
        if absent_key in {key for key, _ in facts}:
            raise ValueError(f"unknown query key is present in facts: {absent_key}")
        if row.metadata["format"] == "alternate":
            fact_text = ";".join(f"{key}={value}" for key, value in facts)
            prompt = f"FACTS[{fact_text}] QUERY[{absent_key}] <A>"
        else:
            fact_text = ";".join(f"{key}={value}" for key, value in facts)
            prompt = f"F:{fact_text};Q={absent_key} <A>"
        metadata = dict(row.metadata)
        metadata.update({
            "target_index": "-1",
            "target_key": absent_key,
            "target_value": "",
            "answerable": "false",
        })
        result.append(RetrievalExample(
            sample_id=f"{split}-{row.sample_id.rsplit('-', 1)[-1]}",
            split=split,
            prompt=prompt,
            target="UNKNOWN",
            metadata=metadata,
        ))
    return result


def symbolic_lookup(row: RetrievalExample) -> str:
    facts, query_key = parse_prompt(row.prompt)
    for index, (key, value) in enumerate(facts):
        if key == query_key:
            return f"P{index:02X}V{value}"
    return "UNKNOWN"


def _assignment_set(rows: list[RetrievalExample]) -> set[str]:
    return {
        item for row in rows
        for item in row.metadata["assignment_hashes"].split(",")
    }


def _payload(rows: list[RetrievalExample]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        facts, query_key = parse_prompt(row.prompt)
        rendered = json.dumps(asdict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        result.append({
            "sample_id": row.sample_id,
            "split": row.split,
            "fact_count": len(facts),
            "query_key": query_key,
            "target": row.target,
            "example_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        })
    return result


def build_suite(seed: int = 17, examples_per_fact_count: int = 4) -> dict[str, list[RetrievalExample]]:
    if examples_per_fact_count < 1:
        raise ValueError("examples_per_fact_count must be positive")
    # Unknown queries are selected from the same 64-key fact vocabulary.
    # Train and held-out query pools are disjoint, but each selected query key
    # appears as a fact in other examples; only its current prompt omits it.
    fact_keys = [f"K{index:03d}" for index in range(64)]
    unknown_key_order = list(fact_keys)
    random.Random(seed + 9001).shuffle(unknown_key_order)
    train_absent_pool = unknown_key_order[:24]
    heldout_absent_pool = unknown_key_order[24:48]

    train_bank = _build_bank(seed, fact_keys, (0, 8))
    assignment_bank = _build_bank(seed + 1, fact_keys, (8, 16))
    train_answerable = _build_rows("train", train_bank, seed, examples_per_fact_count)
    assignment = _build_rows("assignment_ood", assignment_bank, seed + 1, examples_per_fact_count)
    key_bank = _build_bank(seed + 2, [f"U{index:03d}" for index in range(64)])
    key_ood = _build_rows("key_ood", key_bank, seed + 2, examples_per_fact_count)

    format_ood = []
    for row in assignment:
        facts, query_key = parse_prompt(row.prompt)
        fact_text = ";".join(f"{key}={value}" for key, value in facts)
        prompt = f"FACTS[{fact_text}] QUERY[{query_key}] <A>"
        metadata = dict(row.metadata)
        metadata["format"] = "alternate"
        format_ood.append(RetrievalExample(
            sample_id=row.sample_id.replace("assignment_ood", "format_ood"),
            split="format_ood",
            prompt=prompt,
            target=row.target,
            metadata=metadata,
        ))

    train_absent_keys = _allocate_absent_keys(train_answerable, train_absent_pool, seed + 11001)
    heldout_absent_keys = _allocate_absent_keys(assignment, heldout_absent_pool, seed + 12001)
    train_unknown = _unknown_rows(train_answerable, train_absent_keys, "train_unknown")
    unknown_ood = _unknown_rows(assignment, heldout_absent_keys, "unknown_ood")
    train = train_answerable + train_unknown
    suite = {
        "train": train,
        "assignment_ood": assignment,
        "key_ood": key_ood,
        "format_ood": format_ood,
        "unknown_ood": unknown_ood,
    }
    validate_suite(suite, fact_keys, train_absent_keys, heldout_absent_keys)
    return suite


def validate_suite(
    suite: dict[str, list[RetrievalExample]],
    fact_keys: list[str],
    train_absent_keys: list[str],
    heldout_absent_keys: list[str],
) -> dict[str, Any]:
    train_answerable = [row for row in suite["train"] if row.metadata["answerable"] == "true"]
    train_unknown = [row for row in suite["train"] if row.metadata["answerable"] == "false"]
    assignment = suite["assignment_ood"]
    key_ood = suite["key_ood"]
    if _assignment_set(train_answerable) & _assignment_set(assignment):
        raise AssertionError("train/assignment OOD key-value assignment leakage")
    train_vocab = {key for row in train_answerable for key, _ in parse_prompt(row.prompt)[0]}
    assignment_vocab = {key for row in assignment for key, _ in parse_prompt(row.prompt)[0]}
    key_ood_vocab = {key for row in key_ood for key, _ in parse_prompt(row.prompt)[0]}
    if train_vocab != assignment_vocab or train_vocab != set(fact_keys):
        raise AssertionError("assignment OOD must reuse the exact fact-key vocabulary")
    if train_vocab & key_ood_vocab:
        raise AssertionError("key OOD vocabulary overlaps training")
    if len(train_unknown) != len(train_absent_keys) or len(suite["unknown_ood"]) != len(heldout_absent_keys):
        raise AssertionError("unknown split size mismatch")
    if set(train_absent_keys) & set(heldout_absent_keys):
        raise AssertionError("train/held-out absent query keys overlap")
    for row in train_unknown + suite["unknown_ood"]:
        facts, query_key = parse_prompt(row.prompt)
        if query_key in {key for key, _ in facts}:
            raise AssertionError(f"unknown query appears among facts: {row.sample_id}")
    train_unknown_vocab = {parse_prompt(row.prompt)[1] for row in train_unknown}
    heldout_unknown_vocab = {parse_prompt(row.prompt)[1] for row in suite["unknown_ood"]}
    if train_unknown_vocab & heldout_unknown_vocab:
        raise AssertionError("train/held-out unknown query key leakage")
    if not train_unknown_vocab.issubset(train_vocab):
        raise AssertionError("train unknown queries must come from the known fact-key vocabulary")
    if not heldout_unknown_vocab.issubset(assignment_vocab):
        raise AssertionError("held-out unknown queries must come from the known fact-key vocabulary")
    train_fact_occurrences = {key for row in train_answerable for key, _ in parse_prompt(row.prompt)[0]}
    heldout_fact_occurrences = {key for row in assignment for key, _ in parse_prompt(row.prompt)[0]}
    if not train_unknown_vocab.issubset(train_fact_occurrences):
        raise AssertionError("train unknown keys must occur as facts in other train examples")
    if not heldout_unknown_vocab.issubset(heldout_fact_occurrences):
        raise AssertionError("held-out unknown keys must occur as facts in other OOD examples")
    for split, rows in suite.items():
        if any(symbolic_lookup(row) != row.target for row in rows):
            raise AssertionError(f"symbolic lookup control failed for {split}")
    return {
        "status": "PASS",
        "split_counts": {name: len(rows) for name, rows in suite.items()},
        "assignment_overlap_count": len(_assignment_set(train_answerable) & _assignment_set(assignment)),
        "train_fact_key_vocab_size": len(train_vocab),
        "key_ood_vocab_size": len(key_ood_vocab),
        "train_unknown_key_count": len(train_unknown_vocab),
        "heldout_unknown_key_count": len(heldout_unknown_vocab),
        "unknown_key_overlap_count": len(train_unknown_vocab & heldout_unknown_vocab),
        "symbolic_exact_match": {name: 1.0 for name in suite},
    }


def manifest_sha256(suite: dict[str, list[RetrievalExample]]) -> str:
    payload = []
    for split in sorted(suite):
        payload.extend(_payload(suite[split]))
    rendered = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()
