"""Factor-isolated, mixed-answerability retrieval benchmark v2."""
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
UNSEEN_VALUES = tuple(f"N{index:03d}" for index in range(16))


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


def parse_prompt(prompt: str) -> tuple[list[tuple[str, str]], str]:
    if prompt.startswith("F:") and prompt.endswith(" <A>"):
        body = prompt[2:-4]
        if ";Q=" not in body:
            raise ValueError("canonical prompt is missing the query separator")
        facts_text, query = body.rsplit(";Q=", 1)
    elif prompt.startswith("FACTS[") and prompt.endswith(" <A>"):
        body = prompt[6:-4]
        if "] QUERY[" not in body or not body.endswith("]"):
            raise ValueError("alternate prompt is malformed")
        facts_text, query = body[:-1].split("] QUERY[", 1)
    else:
        raise ValueError("unsupported retrieval prompt")
    facts: list[tuple[str, str]] = []
    for item in facts_text.split(";"):
        if "=" not in item:
            raise ValueError("fact is missing key/value separator")
        key, value = item.split("=", 1)
        if not key or not value:
            raise ValueError("fact keys and values must be non-empty")
        facts.append((key, value))
    keys = [key for key, _ in facts]
    if not facts or not query or len(keys) != len(set(keys)):
        raise ValueError("facts must be non-empty with unique keys and a query")
    return facts, query


def _key_number(key: str) -> int:
    try:
        return int(key[1:])
    except (ValueError, IndexError) as error:
        raise ValueError(f"key does not end in a numeric identifier: {key}") from error


def _values_for_key(key: str, partition: str, values: tuple[str, ...]) -> tuple[str, ...]:
    if partition in {"assignment_train", "assignment_test"}:
        number = _key_number(key)
        parity = 0 if partition == "assignment_train" else 1
        return tuple(value for index, value in enumerate(values) if (number + index) % 2 == parity)
    return values


def _build_answerable(
    split: str,
    keys: list[str],
    seed: int,
    examples_per_fact_count: int,
    *,
    assignment_partition: str = "all",
    values: tuple[str, ...] = VALUE_POOL,
    alternate: bool = False,
) -> list[RetrievalExample]:
    rng = random.Random(seed)
    rows: list[RetrievalExample] = []
    serial = 0
    # Cycle a seeded key permutation across all prompt slots. This guarantees
    # identical full key-vocabulary coverage in train and assignment splits.
    key_order = list(keys)
    rng.shuffle(key_order)
    key_cursor = 0
    key_occurrences = {key: 0 for key in keys}
    for fact_count in FACT_COUNTS:
        for _ in range(examples_per_fact_count):
            selected_keys = [
                key_order[(key_cursor + offset) % len(key_order)]
                for offset in range(fact_count)
            ]
            key_cursor = (key_cursor + fact_count) % len(key_order)
            rng.shuffle(selected_keys)
            facts = []
            for key in selected_keys:
                candidates = _values_for_key(key, assignment_partition, values)
                if not candidates:
                    raise AssertionError(f"no values available for key {key}")
                value_index = (
                    _key_number(key) // 2 + key_occurrences[key]
                ) % len(candidates)
                facts.append((key, candidates[value_index]))
                key_occurrences[key] += 1
            target_index = rng.randrange(fact_count)
            target_key, target_value = facts[target_index]
            fact_text = ";".join(f"{key}={value}" for key, value in facts)
            prompt = (
                f"FACTS[{fact_text}] QUERY[{target_key}] <A>"
                if alternate else f"F:{fact_text};Q={target_key} <A>"
            )
            rows.append(RetrievalExample(
                sample_id=f"{split}-{serial:05d}",
                split=split,
                prompt=prompt,
                target=f"P{target_index:02X}V{target_value}",
                metadata={
                    "answerable": "true",
                    "fact_count": str(fact_count),
                    "target_index": str(target_index),
                    "target_key": target_key,
                    "target_value": target_value,
                    "format": "alternate" if alternate else "canonical",
                    "assignment_partition": assignment_partition,
                },
            ))
            serial += 1
    return rows


def _partition_unknown_query_keys(
    keys: list[str], seed: int
) -> tuple[list[str], list[str]]:
    """Split unknown-query IDs into disjoint pools balanced across numeric parity."""
    groups = {
        parity: [key for key in keys if _key_number(key) % 2 == parity]
        for parity in (0, 1)
    }
    for parity, group in groups.items():
        random.Random(seed + parity).shuffle(group)
    train_pool: list[str] = []
    heldout_pool: list[str] = []
    for group in groups.values():
        midpoint = len(group) // 2
        train_pool.extend(group[:midpoint])
        heldout_pool.extend(group[midpoint:])
    if set(train_pool) & set(heldout_pool):
        raise AssertionError("train and held-out unknown query pools must be disjoint")
    if any({_key_number(key) % 2 for key in pool} != {0, 1}
           for pool in (train_pool, heldout_pool)):
        raise AssertionError("both unknown query pools must contain both numeric parities")
    return sorted(train_pool), sorted(heldout_pool)


def _add_unknowns(
    rows: list[RetrievalExample],
    split: str,
    seed: int,
    candidate_keys: list[str],
    query_pool_name: str,
) -> list[RetrievalExample]:
    rng = random.Random(seed)
    seen_as_facts = {key for row in rows for key, _ in parse_prompt(row.prompt)[0]}
    candidates = sorted(set(candidate_keys) & seen_as_facts)
    unknowns: list[RetrievalExample] = []
    for index, row in enumerate(rows):
        facts, _ = parse_prompt(row.prompt)
        present = {key for key, _ in facts}
        absent = [key for key in candidates if key not in present]
        if not absent:
            raise ValueError(
                f"cannot construct an in-vocabulary absent query for {row.sample_id}"
            )
        query = rng.choice(absent)
        fact_text = ";".join(f"{key}={value}" for key, value in facts)
        alternate = row.metadata["format"] == "alternate"
        prompt = (
            f"FACTS[{fact_text}] QUERY[{query}] <A>"
            if alternate else f"F:{fact_text};Q={query} <A>"
        )
        metadata = dict(row.metadata)
        metadata.update({
            "answerable": "false",
            "target_index": "-1",
            "target_key": query,
            "target_value": "",
            "unknown_query_pool": query_pool_name,
            "unknown_query_pool_vocab": ",".join(candidates),
        })
        unknowns.append(RetrievalExample(
            sample_id=f"{split}-unknown-{index:05d}",
            split=split,
            prompt=prompt,
            target="UNKNOWN",
            metadata=metadata,
        ))
    return rows + unknowns


def symbolic_lookup(row: RetrievalExample) -> str:
    facts, query = parse_prompt(row.prompt)
    for index, (key, value) in enumerate(facts):
        if key == query:
            return f"P{index:02X}V{value}"
    return "UNKNOWN"


def _pair_set(rows: list[RetrievalExample]) -> set[tuple[str, str]]:
    return {
        (key, value)
        for row in rows
        for key, value in parse_prompt(row.prompt)[0]
    }


def validate_suite(suite: dict[str, list[RetrievalExample]]) -> dict[str, Any]:
    required = {
        "train", "validation", "assignment_ood", "key_id_ood",
        "key_prefix_ood", "unseen_value_ood", "format_ood",
    }
    if set(suite) != required:
        raise AssertionError(f"unexpected benchmark v2 splits: {sorted(suite)}")

    train_answerable = [row for row in suite["train"] if row.metadata["answerable"] == "true"]
    train_pairs = _pair_set(train_answerable)
    assignment_answerable = [
        row for row in suite["assignment_ood"] if row.metadata["answerable"] == "true"
    ]
    assignment_pairs = _pair_set(assignment_answerable)
    train_keys = {key for row in train_answerable for key, _ in parse_prompt(row.prompt)[0]}
    assignment_keys = {
        key for row in assignment_answerable for key, _ in parse_prompt(row.prompt)[0]
    }
    train_values = {value for _, value in train_pairs}
    assignment_values = {value for _, value in assignment_pairs}
    if train_keys != assignment_keys:
        raise AssertionError("assignment OOD must reuse the exact training key vocabulary")
    if train_pairs & assignment_pairs:
        raise AssertionError("assignment OOD contains a training key/value pair")
    if train_values != assignment_values:
        raise AssertionError("assignment OOD must reuse the training value vocabulary")

    key_id_keys = {
        key for row in suite["key_id_ood"] if row.metadata["answerable"] == "true"
        for key, _ in parse_prompt(row.prompt)[0]
    }
    prefix_keys = {
        key for row in suite["key_prefix_ood"] if row.metadata["answerable"] == "true"
        for key, _ in parse_prompt(row.prompt)[0]
    }
    if any(not key.startswith("K") or _key_number(key) < 64 for key in key_id_keys):
        raise AssertionError("key-ID OOD must use unseen numeric IDs with the known K prefix")
    if any(not key.startswith("X") for key in prefix_keys):
        raise AssertionError("prefix OOD must use the held-out X prefix")
    unseen_values = {
        value for row in suite["unseen_value_ood"] if row.metadata["answerable"] == "true"
        for _, value in parse_prompt(row.prompt)[0]
    }
    if unseen_values & train_values:
        raise AssertionError("unseen-value OOD overlaps the training value vocabulary")

    split_checks: dict[str, Any] = {}
    for split, rows in suite.items():
        answerable = [row for row in rows if row.metadata["answerable"] == "true"]
        unknown = [row for row in rows if row.metadata["answerable"] == "false"]
        if split not in {"train", "validation"}:
            if len(answerable) != len(unknown) or not answerable:
                raise AssertionError(f"{split} must contain a balanced answerable/unknown mixture")
        if any(symbolic_lookup(row) != row.target for row in rows):
            raise AssertionError(f"symbolic oracle failed for {split}")
        fact_vocab = {key for row in answerable for key, _ in parse_prompt(row.prompt)[0]}
        unknown_queries = {parse_prompt(row.prompt)[1] for row in unknown}
        for row in unknown:
            facts, query = parse_prompt(row.prompt)
            if query in {key for key, _ in facts}:
                raise AssertionError(f"unknown query is present in its facts: {row.sample_id}")
        if not unknown_queries.issubset(fact_vocab):
            raise AssertionError(f"{split} unknown queries must occur as facts in other examples")
        split_checks[split] = {
            "total": len(rows),
            "answerable": len(answerable),
            "unknown": len(unknown),
            "fact_key_vocab_size": len(fact_vocab),
            "unknown_query_vocab_size": len(unknown_queries),
        }

    train_unknown_rows = [
        row for row in suite["train"] if row.metadata["answerable"] == "false"
    ]
    heldout_unknown_rows = [
        row for split in ("validation", "assignment_ood", "unseen_value_ood", "format_ood")
        for row in suite[split] if row.metadata["answerable"] == "false"
    ]
    train_unknown_keys = {row.metadata["target_key"] for row in train_unknown_rows}
    heldout_unknown_keys = {row.metadata["target_key"] for row in heldout_unknown_rows}
    if train_unknown_keys & heldout_unknown_keys:
        raise AssertionError("train and held-out unknown query keys must be disjoint")
    if any(row.metadata.get("unknown_query_pool") != "train_known" for row in train_unknown_rows):
        raise AssertionError("train unknown examples must use the train-known query pool")
    if any(row.metadata.get("unknown_query_pool") != "heldout_known" for row in heldout_unknown_rows):
        raise AssertionError("held-out known-key unknown examples must use the held-out query pool")
    if not train_unknown_rows or not heldout_unknown_rows:
        raise AssertionError("train and held-out unknown query pools must be non-empty")
    train_pool_vocab = set(train_unknown_rows[0].metadata["unknown_query_pool_vocab"].split(","))
    heldout_pool_vocab = set(heldout_unknown_rows[0].metadata["unknown_query_pool_vocab"].split(","))
    if train_pool_vocab & heldout_pool_vocab:
        raise AssertionError("train and held-out query-pool vocabularies must be disjoint")
    if train_pool_vocab | heldout_pool_vocab != train_keys:
        raise AssertionError("train and held-out query pools must partition the full known fact vocabulary")
    for name, keys in (("train", train_pool_vocab), ("heldout", heldout_pool_vocab)):
        if {_key_number(key) % 2 for key in keys} != {0, 1}:
            raise AssertionError(f"{name} query pool must be balanced across numeric parities")
    if not train_unknown_keys.issubset(train_pool_vocab):
        raise AssertionError("sampled train unknown query escaped its query pool")
    if not heldout_unknown_keys.issubset(heldout_pool_vocab):
        raise AssertionError("sampled held-out unknown query escaped its query pool")

    if any(row.metadata["format"] != "alternate" for row in suite["format_ood"]):
        raise AssertionError("format OOD must use alternate serialization")
    assignment_rows = suite["assignment_ood"]
    format_rows = suite["format_ood"]
    if len(assignment_rows) != len(format_rows):
        raise AssertionError("format OOD must be paired one-to-one with assignment OOD")
    for assignment_row, format_row in zip(assignment_rows, format_rows, strict=True):
        if (
            parse_prompt(assignment_row.prompt) != parse_prompt(format_row.prompt)
            or assignment_row.target != format_row.target
            or assignment_row.metadata["answerable"] != format_row.metadata["answerable"]
            or assignment_row.metadata["target_index"] != format_row.metadata["target_index"]
        ):
            raise AssertionError("format OOD may change serialization only")
    for split in ("train", "validation", "assignment_ood", "key_id_ood",
                  "key_prefix_ood", "unseen_value_ood"):
        if any(row.metadata["format"] != "canonical" for row in suite[split]):
            raise AssertionError(f"{split} must use canonical serialization")

    max_prompt_bytes = max(
        len(row.prompt.encode("utf-8")) for rows in suite.values() for row in rows
    )
    if max_prompt_bytes > 512:
        raise AssertionError(
            f"benchmark prompt is {max_prompt_bytes} bytes; common context limit is 512"
        )

    return {
        "status": "PASS",
        "max_prompt_bytes": max_prompt_bytes,
        "common_context_bytes": 512,
        "split_counts": split_checks,
        "assignment_pair_overlap": len(train_pairs & assignment_pairs),
        "assignment_key_vocab_match": train_keys == assignment_keys,
        "assignment_value_vocab_match": train_values == assignment_values,
        "unseen_value_overlap": len(unseen_values & train_values),
        "format_semantics_match": True,
        "train_unknown_query_vocab_size": len(train_unknown_keys),
        "heldout_unknown_query_vocab_size": len(heldout_unknown_keys),
        "train_heldout_unknown_query_overlap": len(train_unknown_keys & heldout_unknown_keys),
        "oracle_exact_match": {split: 1.0 for split in suite},
    }


def build_suite(seed: int = 17, examples_per_fact_count: int = 24) -> dict[str, list[RetrievalExample]]:
    if examples_per_fact_count < 1:
        raise ValueError("examples_per_fact_count must be positive")
    known_keys = [f"K{index:03d}" for index in range(64)]
    unseen_id_keys = [f"K{index:03d}" for index in range(64, 128)]
    unseen_prefix_keys = [f"X{index:03d}" for index in range(64)]
    train_unknown_keys, heldout_unknown_keys = _partition_unknown_query_keys(
        known_keys, seed
    )

    train_answerable = _build_answerable(
        "train", known_keys, seed, examples_per_fact_count,
        assignment_partition="assignment_train",
    )
    validation_answerable = _build_answerable(
        "validation", known_keys, seed + 1, examples_per_fact_count,
        assignment_partition="assignment_train",
    )
    assignment = _build_answerable(
        "assignment_ood", known_keys, seed + 2, examples_per_fact_count,
        assignment_partition="assignment_test",
    )
    key_id = _build_answerable(
        "key_id_ood", unseen_id_keys, seed + 3, examples_per_fact_count,
    )
    key_prefix = _build_answerable(
        "key_prefix_ood", unseen_prefix_keys, seed + 4, examples_per_fact_count,
    )
    unseen_value = _build_answerable(
        "unseen_value_ood", known_keys, seed + 5, examples_per_fact_count,
        values=UNSEEN_VALUES,
    )
    assignment_rows = _add_unknowns(
        assignment, "assignment_ood", seed + 103, heldout_unknown_keys, "heldout_known"
    )
    # Format OOD is a strict paired serialization transform: facts, query,
    # answerability, and target bytes are copied exactly from Assignment OOD.
    format_rows: list[RetrievalExample] = []
    for index, row in enumerate(assignment_rows):
        facts, query = parse_prompt(row.prompt)
        fact_text = ";".join(f"{key}={value}" for key, value in facts)
        metadata = dict(row.metadata)
        metadata["format"] = "alternate"
        format_rows.append(RetrievalExample(
            sample_id=f"format_ood-{index:05d}",
            split="format_ood",
            prompt=f"FACTS[{fact_text}] QUERY[{query}] <A>",
            target=row.target,
            metadata=metadata,
        ))

    suite = {
        "train": _add_unknowns(train_answerable, "train", seed + 101, train_unknown_keys, "train_known"),
        "validation": _add_unknowns(
            validation_answerable, "validation", seed + 102, heldout_unknown_keys, "heldout_known"
        ),
        "assignment_ood": assignment_rows,
        "key_id_ood": _add_unknowns(
            key_id, "key_id_ood", seed + 104, unseen_id_keys, "key_id_ood"
        ),
        "key_prefix_ood": _add_unknowns(
            key_prefix, "key_prefix_ood", seed + 105, unseen_prefix_keys, "key_prefix_ood"
        ),
        "unseen_value_ood": _add_unknowns(
            unseen_value, "unseen_value_ood", seed + 106, heldout_unknown_keys, "heldout_known"
        ),
        "format_ood": format_rows,
    }
    validate_suite(suite)
    return suite


def manifest_sha256(suite: dict[str, list[RetrievalExample]]) -> str:
    payload = []
    for split in sorted(suite):
        for row in suite[split]:
            payload.append({
                "split": split,
                "sample_id": row.sample_id,
                "prompt": row.prompt,
                "target": row.target,
                "metadata": row.metadata,
            })
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
