"""Deterministic synthetic cognitive benchmark generators.

These tasks measure narrow operational skills, not general intelligence.
Every example is a prompt/completion pair encoded as ordinary UTF-8 text.
"""
from __future__ import annotations

import json
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TaskExample:
    task: str
    split: str
    prompt: str
    target: str
    metadata: dict[str, str]


def serialize_example(example: TaskExample) -> str:
    """Return one stable JSONL record, preserving Unicode."""
    return json.dumps(asdict(example), ensure_ascii=False, sort_keys=True)


def _example(task: str, split: str, prompt: str, target: str, **metadata: str) -> TaskExample:
    return TaskExample(task, split, prompt, target, metadata)


def _split_offset(split: str) -> int:
    return {"train": 0, "dev": 100_000, "test": 200_000, "ood": 300_000}.get(split, 900_000)


def delayed_retrieval(seed: int, count: int, split: str) -> list[TaskExample]:
    """Retrieve a key/value across distractors; splits use disjoint key namespaces."""
    rng = random.Random(seed)
    result = []
    for index in range(count):
        key = f"K{index + _split_offset(split):06d}"
        value = f"V{rng.randrange(100000, 999999)}"
        distractors = [f"D{rng.randrange(100000, 999999)}" for _ in range(8)]
        facts = [f"{key}={value}", *(f"noise{n}={v}" for n, v in enumerate(distractors))]
        rng.shuffle(facts)
        prompt = (
            "<FACTS> " + " ; ".join(facts)
            + " <QUERY> retrieve " + key + " <ANSWER>"
        )
        result.append(_example("delayed_retrieval", split, prompt, value, key=key))
    return result


def compositional_rules(seed: int, count: int, split: str) -> list[TaskExample]:
    """Train on AND/OR compositions; OOD uses XOR-containing four-variable rules."""
    rng = random.Random(seed)
    result = []
    for index in range(count):
        namespace = rng.randrange(1_000_000_000)
        names = [f"v{namespace}_{letter}" for letter in "ABCD"]
        values = [rng.randrange(2) for _ in names]
        env = dict(zip(names, values, strict=True))
        a, b, c, d = (env[name] for name in names)
        if split == "ood":
            expression = f"XOR(AND({names[0]},{names[1]}),OR({names[2]},{names[3]}))"
            value = (a & b) ^ (c | d)
        else:
            expression = f"AND(OR({names[0]},{names[1]}),XOR({names[2]},{names[3]}))"
            value = (a | b) & (c ^ d)
        facts = "; ".join(f"{name}={env[name]}" for name in names)
        prompt = f"<FACTS> {facts} <RULE> Z={expression} <QUERY> Z <ANSWER>"
        result.append(_example("compositional_rules", split, prompt, str(value)))
    return result


def causal_intervention(seed: int, count: int, split: str) -> list[TaskExample]:
    """Evaluate intervention semantics under multiple structural equations."""
    rng = random.Random(seed)
    result = []
    for index in range(count):
        namespace = rng.randrange(1_000_000_000)
        x_name, u_name = f"X{namespace}", f"U{namespace}"
        x, u = rng.randrange(2), rng.randrange(2)
        if split == "ood":
            equation = f"XOR({x_name},{u_name})"
            intervention = 1 - x
            target = str(intervention ^ u)
        else:
            equation = f"AND({x_name},{u_name})" if index % 2 == 0 else f"OR({x_name},{u_name})"
            intervention = 1
            target = str((intervention & u) if index % 2 == 0 else (intervention | u))
        observed_y = (x ^ u) if split == "ood" else ((x & u) if index % 2 == 0 else (x | u))
        prompt = (
            f"<SCM> Y={equation}; observed {x_name}={x}, Y={observed_y}; "
            f"exogenous {u_name} is fixed at {u} "
            f"<INTERVENTION> do({x_name}={intervention}) "
            "<QUERY> counterfactual Y <ANSWER>"
        )
        result.append(_example(
            "causal_intervention", split, prompt, target,
            observed_x=str(x), exogenous_u=str(u), equation=equation,
        ))
    return result


def grid_planning(seed: int, count: int, split: str) -> list[TaskExample]:
    """Shortest path on obstacle-free grids with disjoint size ranges for OOD."""
    rng = random.Random(seed)
    result = []
    for index in range(count):
        if split == "ood":
            width, height = 8 + index, 5 + (index % 5)
        else:
            width, height = 3 + index, 3 + (index % 4)
        origin = (rng.randrange(1_000_000), rng.randrange(1_000_000))
        start = (origin[0] + rng.randrange(width), origin[1] + rng.randrange(height))
        goal = (origin[0] + rng.randrange(width), origin[1] + rng.randrange(height))
        while goal == start:
            goal = (rng.randrange(width), rng.randrange(height))
        horizontal = ("R" if goal[0] > start[0] else "L") * abs(goal[0] - start[0])
        vertical = ("D" if goal[1] > start[1] else "U") * abs(goal[1] - start[1])
        target = horizontal + vertical or "STAY"
        prompt = (
            f"<GRID> origin={origin[0]},{origin[1]}; width={width}; height={height}; obstacles=none; "
            f"start={start[0]},{start[1]}; goal={goal[0]},{goal[1]} "
            "<GOAL> shortest action sequence <ANSWER>"
        )
        result.append(_example("grid_planning", split, prompt, target))
    return result


def selective_unknown(seed: int, count: int, split: str) -> list[TaskExample]:
    """Answer only when a queried fact is present; each split has disjoint entities."""
    rng = random.Random(seed)
    result = []
    for index in range(count):
        entity = f"entity_{index + _split_offset(split)}"
        known = rng.choice([True, False])
        facts = f"{entity}.color=blue; other.color=red"
        query = f"{entity}.color" if known else f"{entity}.mass"
        target = "blue" if known else "UNKNOWN"
        prompt = f"<FACTS> {facts} <QUERY> {query} <CONFIDENCE> answer-or-abstain <ANSWER>"
        result.append(_example("selective_unknown", split, prompt, target))
    return result


GENERATORS = (
    delayed_retrieval,
    compositional_rules,
    causal_intervention,
    grid_planning,
    selective_unknown,
)


def build_partitioned_suite(
    seed: int = 0,
    examples_per_task: int = 128,
) -> dict[str, list[TaskExample]]:
    """Build deterministic train/dev/test/OOD splits without relabeling examples."""
    if examples_per_task < 1:
        raise ValueError("examples_per_task must be positive")
    partitions = {name: [] for name in ("train", "dev", "test", "ood")}
    split_seed_offsets = {"train": 0, "dev": 10_000, "test": 20_000, "ood": 30_000}
    for split, examples in partitions.items():
        for offset, generator in enumerate(GENERATORS):
            examples.extend(
                generator(seed + split_seed_offsets[split] + offset, examples_per_task, split)
            )
    validate_suite(item for examples in partitions.values() for item in examples)
    return partitions


def build_suite(seed: int = 0, examples_per_task: int = 128) -> tuple[list[TaskExample], list[TaskExample]]:
    """Backward-compatible train/OOD view of the partitioned suite."""
    partitions = build_partitioned_suite(seed, examples_per_task)
    return partitions["train"], partitions["ood"]


def validate_suite(examples: Iterable[TaskExample]) -> None:
    """Reject malformed or exact duplicate prompts within each task."""
    seen: set[tuple[str, str]] = set()
    for item in examples:
        if not item.prompt.endswith("<ANSWER>") or not item.target:
            raise ValueError("each example needs an answer marker and non-empty target")
        key = (item.task, item.prompt)
        if key in seen:
            raise ValueError("duplicate prompt within suite")
        seen.add(key)
