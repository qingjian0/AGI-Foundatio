"""Benchmark split audit and deterministic symbolic/oracle retrieval baselines."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from agi_ai.benchmark import TaskExample
from scripts.run_retrieval_diagnostic import build_retrieval_examples


def parse_prompt(prompt: str):
    try:
        body = prompt.split("F:", 1)[1].split(";Q=", 1)
        facts_text, query_text = body[0], body[1]
        query_key = query_text.split()[0]
        facts = [item.split("=", 1) for item in facts_text.split(";")]
        if any(len(item) != 2 for item in facts):
            raise ValueError("malformed fact")
        return facts, query_key
    except (IndexError, ValueError) as exc:
        raise ValueError(f"invalid retrieval prompt: {prompt!r}") from exc


def symbolic_lookup(example: TaskExample) -> str:
    facts, query_key = parse_prompt(example.prompt)
    for index, (key, value) in enumerate(facts):
        if key == query_key:
            return f"P{index:X}V{value}"
    return "UNKNOWN"


def oracle_lookup(example: TaskExample) -> str:
    if example.metadata.get("answerable", "true") != "true":
        return "UNKNOWN"
    return f"P{int(example.metadata['target_index']):X}V{example.metadata['target_value']}"


def random_lookup(example: TaskExample, rng: random.Random) -> str:
    facts, query_key = parse_prompt(example.prompt)
    if not any(key == query_key for key, _ in facts):
        return "UNKNOWN"
    index = rng.randrange(len(facts))
    return f"P{index:X}V{facts[index][1]}"


def position_lookup(example: TaskExample) -> str:
    facts, query_key = parse_prompt(example.prompt)
    if not any(key == query_key for key, _ in facts):
        return "UNKNOWN"
    index = 0
    return f"P{index:X}V{facts[index][1]}"


def manifest_row(example: TaskExample):
    payload = json.dumps({
        "task": example.task, "split": example.split, "prompt": example.prompt,
        "target": example.target, "metadata": example.metadata,
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    facts, query_key = parse_prompt(example.prompt)
    return {
        "task": example.task, "split": example.split,
        "prompt": example.prompt, "target": example.target,
        "metadata": example.metadata,
        "query_key": query_key,
        "assignment_sha256": hashlib.sha256(
            (query_key + "=" + example.metadata.get("target_value", "")).encode()
        ).hexdigest(),
        "example_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "fact_count": len(facts),
    }


def run_contract(seed: int = 17, examples_per_condition: int = 8):
    train = build_retrieval_examples(seed, "train", examples_per_condition)
    ood = build_retrieval_examples(seed, "ood", examples_per_condition)
    train_assignments = {
        (row.metadata["target_key"], row.metadata["target_value"]) for row in train
    }
    ood_assignments = {
        (row.metadata["target_key"], row.metadata["target_value"]) for row in ood
    }
    if train_assignments & ood_assignments:
        raise AssertionError("train/OOD key-value assignment overlap")
    if len(train) != len(ood):
        raise AssertionError("train/OOD example counts differ")
    expected_conditions = {
        (str(facts), pos, str(length))
        for facts in (4, 8, 12)
        for pos in ("front", "middle", "end")
        for length in (2, 4, 6)
    }
    observed = {
        (row.metadata["fact_count"], row.metadata["target_position"], row.metadata["value_length"])
        for row in ood
    }
    if observed != expected_conditions:
        raise AssertionError("OOD condition grid is incomplete")
    rng = random.Random(seed + 9001)
    baselines = {
        "symbolic_lookup": [symbolic_lookup(row) for row in ood],
        "oracle_locator_copy": [oracle_lookup(row) for row in ood],
        "random_fact": [random_lookup(row, rng) for row in ood],
        "first_position_heuristic": [position_lookup(row) for row in ood],
    }
    scores = {
        name: sum(pred == row.target for pred, row in zip(predictions, ood)) / len(ood)
        for name, predictions in baselines.items()
    }
    if scores["symbolic_lookup"] != 1.0 or scores["oracle_locator_copy"] != 1.0:
        raise AssertionError("symbolic/oracle upper-bound baseline did not solve the benchmark")
    return {
        "schema_version": "retrieval-benchmark-contract-v1",
        "hash_contract": {"assignment": "sha256(query_key=target_value UTF-8)",
                          "example": "sha256(canonical JSON UTF-8)"},
        "seed": seed, "examples_per_condition": examples_per_condition,
        "condition_count": len(expected_conditions),
        "train_examples": len(train), "ood_examples": len(ood),
        "train_assignment_count": len(train_assignments),
        "ood_assignment_count": len(ood_assignments),
        "assignment_overlap_count": len(train_assignments & ood_assignments),
        "baseline_ood_exact_match": scores,
        "train_manifest": [manifest_row(row) for row in train],
        "ood_manifest": [manifest_row(row) for row in ood],
        "status": "PASS",
        "warning": "Synthetic benchmark contract only; no neural capability claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--examples-per-condition", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_contract(args.seed, args.examples_per_condition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "ood_examples": result["ood_examples"],
                      "symbolic": result["baseline_ood_exact_match"]["symbolic_lookup"],
                      "oracle": result["baseline_ood_exact_match"]["oracle_locator_copy"]}))


if __name__ == "__main__":
    main()
