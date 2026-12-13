"""G4 retrieval stress benchmark v0.3 with symbolic and oracle controls.

This is a benchmark-contract tool, not a neural capability evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.retrieval_pointer_v03 import absent_key_for_prompt

FACT_COUNTS = (4, 8, 12, 16, 24, 32)
VALUE_POOL = (
    "0001", "123456", "A7", "B_2", "東京", "猫42", "Ω9", "naïve",
    "x-17", "000000", "alpha", "42beta", "Δ3", "終端", "qwerty", "Z9",
)
SEPARATOR = ";"


@dataclass(frozen=True)
class Example:
    sample_id: str
    split: str
    prompt: str
    target: str
    metadata: dict[str, str]


def _pair_hash(key: str, value: str) -> str:
    return hashlib.sha256(f"{key}={value}".encode("utf-8")).hexdigest()


def _make_value_banks(seed: int, key_prefix: str, key_count: int, half: int | None = None):
    rng = random.Random(seed)
    bank = {}
    for index in range(key_count):
        key = f"{key_prefix}{index:03d}"
        values = list(VALUE_POOL)
        # Rotate before shuffling so both assignment partitions contain every value globally.
        shift = index % len(values)
        values = values[shift:] + values[:shift]
        if half is not None:
            values = values[:half]
        rng.shuffle(values)
        bank[key] = values
    return bank


def _build_rows(
    split: str,
    bank: dict[str, list[str]],
    seed: int,
    examples_per_fact_count: int,
    *,
    alternate_format: bool = False,
) -> list[Example]:
    rng = random.Random(seed)
    rows = []
    serial = 0
    key_order = sorted(bank)
    key_cursor = 0
    for fact_count in FACT_COUNTS:
        for _ in range(examples_per_fact_count):
            keys = []
            while len(keys) < fact_count:
                key = key_order[key_cursor % len(key_order)]
                key_cursor += 1
                if bank[key] and key not in keys:
                    keys.append(key)
            facts = [(key, rng.choice(bank[key])) for key in keys]
            for key, value in facts:
                bank[key].remove(value)
            target_index = rng.randrange(fact_count)
            target_key, target_value = facts[target_index]
            fact_text = SEPARATOR.join(f"{key}={value}" for key, value in facts)
            if alternate_format:
                prompt = f"FACTS[{fact_text}] QUERY[{target_key}] <A>"
            else:
                prompt = f"F:{fact_text};Q={target_key} <A>"
            rows.append(Example(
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
                    "format": "alternate" if alternate_format else "canonical",
                    "assignment_hashes": ",".join(_pair_hash(k, v) for k, v in facts),
                },
            ))
            serial += 1
    return rows


def _unknown_rows(rows: list[Example]) -> list[Example]:
    result = []
    reserved_keys: set[str] = set()
    for row in rows:
        metadata = dict(row.metadata)
        absent_key = absent_key_for_prompt(row.prompt, reserved_keys=reserved_keys)
        reserved_keys.add(absent_key)
        metadata.update({
            "target_index": "-1",
            "target_key": absent_key,
            "target_value": "",
            "answerable": "false",
            "assignment_hashes": row.metadata["assignment_hashes"],
        })
        if metadata["format"] == "alternate":
            prompt = row.prompt.rsplit(" QUERY[", 1)[0] + f" QUERY[{absent_key}] <A>"
        else:
            prompt = row.prompt.rsplit(";Q=", 1)[0] + f";Q={absent_key} <A>"
        result.append(Example(
            sample_id=row.sample_id + "-unknown",
            split=row.split + "-unknown",
            prompt=prompt,
            target="UNKNOWN",
            metadata=metadata,
        ))
    return result


def build_suite(seed: int = 17, examples_per_fact_count: int = 4) -> dict[str, list[Example]]:
    if examples_per_fact_count < 1:
        raise ValueError("examples_per_fact_count must be positive")

    # Same key/value vocabulary, disjoint per-key assignments.
    train_bank = _make_value_banks(seed, "K", 64, half=8)
    ood_bank = _make_value_banks(seed + 1, "K", 64, half=8)
    # Make the two halves disjoint while keeping the global value vocabulary shared.
    for index in range(64):
        key = f"K{index:03d}"
        rotated = list(VALUE_POOL[index % len(VALUE_POOL):]) + list(VALUE_POOL[:index % len(VALUE_POOL)])
        train_bank[key] = rotated[:8]
        ood_bank[key] = rotated[8:]
    train = _build_rows("train", train_bank, seed, examples_per_fact_count)
    assignment_ood = _build_rows("assignment_ood", ood_bank, seed + 1, examples_per_fact_count)

    key_ood_bank = _make_value_banks(seed + 2, "U", 64, half=None)
    key_ood = _build_rows("key_ood", key_ood_bank, seed + 2, examples_per_fact_count)

    format_ood = []
    for row in assignment_ood:
        facts, query_key = parse_prompt(row.prompt)
        fact_text = SEPARATOR.join(f"{key}={value}" for key, value in facts)
        prompt = f"FACTS[{fact_text}] QUERY[{query_key}] <A>"
        metadata = dict(row.metadata)
        metadata["format"] = "alternate"
        format_ood.append(Example(
            sample_id=row.sample_id.replace("assignment_ood", "format_ood"),
            split="format_ood",
            prompt=prompt,
            target=row.target,
            metadata=metadata,
        ))

    return {
        "train": train,
        "assignment_ood": assignment_ood,
        "key_ood": key_ood,
        "format_ood": format_ood,
        "unknown_ood": _unknown_rows(assignment_ood),
    }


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
        raise ValueError("unsupported retrieval prompt format")

    facts = []
    for item in facts_text.split(SEPARATOR):
        if "=" not in item:
            raise ValueError("fact is missing key/value separator")
        key, value = item.split("=", 1)
        if not key or not value:
            raise ValueError("fact key and value must be non-empty")
        facts.append((key, value))
    if not facts or not query_key:
        raise ValueError("facts and query key must be non-empty")
    keys = [key for key, _ in facts]
    if len(keys) != len(set(keys)):
        raise ValueError("fact keys must be unique within a prompt")
    return facts, query_key


def symbolic_lookup(example: Example) -> str:
    facts, query_key = parse_prompt(example.prompt)
    for index, (key, value) in enumerate(facts):
        if key == query_key:
            return f"P{index:02X}V{value}"
    return "UNKNOWN"


def oracle_lookup(example: Example) -> str:
    if example.metadata["answerable"] != "true":
        return "UNKNOWN"
    return f"P{int(example.metadata['target_index']):02X}V{example.metadata['target_value']}"


def _assignments(rows: list[Example]) -> set[str]:
    return {
        assignment
        for row in rows
        for assignment in row.metadata["assignment_hashes"].split(",")
    }


def _score(rows: list[Example], predictor) -> dict[str, Any]:
    correct = sum(predictor(row) == row.target for row in rows)
    return {
        "correct": correct,
        "examples": len(rows),
        "exact_match": correct / len(rows) if rows else 0.0,
    }


def run_contract(seed: int = 17, examples_per_fact_count: int = 4) -> dict[str, Any]:
    suite = build_suite(seed, examples_per_fact_count)
    train_assignments = _assignments(suite["train"])
    ood_assignments = _assignments(suite["assignment_ood"])
    overlap = train_assignments & ood_assignments
    if overlap:
        raise AssertionError(f"train/assignment OOD overlap: {len(overlap)}")

    train_keys = {key for row in suite["train"] for key, _ in parse_prompt(row.prompt)[0]}
    assignment_keys = {key for row in suite["assignment_ood"] for key, _ in parse_prompt(row.prompt)[0]}
    key_ood_keys = {key for row in suite["key_ood"] for key, _ in parse_prompt(row.prompt)[0]}
    if train_keys != assignment_keys:
        raise AssertionError("assignment OOD must reuse the training key vocabulary")
    if train_keys & key_ood_keys:
        raise AssertionError("key OOD namespace overlaps training")

    reports = {}
    for name, rows in suite.items():
        symbolic = _score(rows, symbolic_lookup)
        oracle = _score(rows, oracle_lookup)
        if symbolic["exact_match"] != 1.0 or oracle["exact_match"] != 1.0:
            raise AssertionError(f"symbolic/oracle control failed for {name}")
        reports[name] = {"symbolic_lookup": symbolic, "oracle_locator_copy": oracle}

    manifest = []
    for split, rows in suite.items():
        for row in rows:
            facts, query_key = parse_prompt(row.prompt)
            payload = json.dumps(asdict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            manifest.append({
                "sample_id": row.sample_id,
                "split": split,
                "prompt": row.prompt,
                "target": row.target,
                "query_key": query_key,
                "fact_count": len(facts),
                "target_index": int(row.metadata["target_index"]),
                "target_value": row.metadata["target_value"],
                "example_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                "assignment_hashes": row.metadata["assignment_hashes"].split(","),
            })

    return {
        "schema_version": "architecture-retrieval-stress-v0.3",
        "seed": seed,
        "fact_counts": list(FACT_COUNTS),
        "examples_per_fact_count": examples_per_fact_count,
        "split_counts": {name: len(rows) for name, rows in suite.items()},
        "train_assignment_count": len(train_assignments),
        "assignment_ood_assignment_count": len(ood_assignments),
        "assignment_overlap_count": len(overlap),
        "train_key_vocab_size": len(train_keys),
        "assignment_ood_key_vocab_size": len(assignment_keys),
        "key_ood_key_vocab_size": len(key_ood_keys),
        "baseline_results": reports,
        "manifest": manifest,
        "status": "PASS",
        "warning": "Synthetic benchmark-contract validation only; no neural architecture score is produced.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--examples-per-fact-count", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_contract(args.seed, args.examples_per_fact_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "fact_counts": result["fact_counts"],
        "split_counts": result["split_counts"],
        "assignment_overlap_count": result["assignment_overlap_count"],
        "baseline_results": result["baseline_results"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
