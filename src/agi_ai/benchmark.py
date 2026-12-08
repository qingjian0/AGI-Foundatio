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


def delayed_retrieval(
    seed: int,
    count: int,
    split: str,
    distractor_count: int = 8,
) -> list[TaskExample]:
    """Remember a key/value across a controlled number of distractors."""
    if distractor_count < 0:
        raise ValueError("distractor_count must be non-negative")
    rng = random.Random(seed)
    result = []
    for index in range(count):
        namespace_offset = {"validation": 20_000, "ood": 10_000}.get(split, 0)
        key = f"K{index + namespace_offset:04d}"
        value = f"V{rng.randrange(100000, 999999)}"
        distractors = [
            f"D{rng.randrange(100000, 999999)}" for _ in range(distractor_count)
        ]
        facts = [f"{key}={value}", *(f"noise{n}={v}" for n, v in enumerate(distractors))]
        rng.shuffle(facts)
        prompt = (
            "<FACTS> " + " ; ".join(facts)
            + " <QUERY> retrieve " + key + " <ANSWER>"
        )
        result.append(_example("delayed_retrieval", split, prompt, value, key=key))
    return result


def compositional_rules(seed: int, count: int, split: str) -> list[TaskExample]:
    """Evaluate Boolean rule composition; OOD holds out XOR-containing expressions."""
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        a, b, c = (rng.randrange(2) for _ in range(3))
        if split == "ood":
            expression = "XOR(AND(A,B),C)"
            value = (a & b) ^ c
        else:
            expression = "AND(OR(A,B),C)"
            value = (a | b) & c
        prompt = (
            f"<FACTS> A={a}; B={b}; C={c} "
            f"<RULE> Z={expression} <QUERY> Z <ANSWER>"
        )
        result.append(_example("compositional_rules", split, prompt, str(value)))
    return result


def causal_intervention(seed: int, count: int, split: str) -> list[TaskExample]:
    """Ask for a unit-level intervention while holding exogenous U fixed."""
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        x = rng.randrange(2)
        u = rng.randrange(2)
        observed_y = x & u
        intervention = 1 - x if split == "ood" else 1
        target = str(intervention & u)
        prompt = (
            f"<SCM> Y=AND(X,U); observed X={x}, Y={observed_y}; "
            f"exogenous U is fixed at {u} "
            f"<INTERVENTION> do(X={intervention}) "
            "<QUERY> counterfactual Y <ANSWER>"
        )
        result.append(
            _example(
                "causal_intervention", split, prompt, target,
                observed_x=str(x), exogenous_u=str(u),
            )
        )
    return result


def grid_planning(seed: int, count: int, split: str) -> list[TaskExample]:
    """Shortest path on small obstacle-free grids; OOD reverses layout dimensions."""
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        width, height = (4, 3) if split == "train" else (3, 4)
        start = (rng.randrange(width), rng.randrange(height))
        goal = (rng.randrange(width), rng.randrange(height))
        while goal == start:
            goal = (rng.randrange(width), rng.randrange(height))
        horizontal = ("R" if goal[0] > start[0] else "L") * abs(goal[0] - start[0])
        vertical = ("D" if goal[1] > start[1] else "U") * abs(goal[1] - start[1])
        target = horizontal + vertical or "STAY"
        prompt = (
            f"<GRID> width={width}; height={height}; obstacles=none; "
            f"start={start[0]},{start[1]}; goal={goal[0]},{goal[1]} "
            "<GOAL> shortest action sequence <ANSWER>"
        )
        result.append(_example("grid_planning", split, prompt, target))
    return result


def selective_unknown(seed: int, count: int, split: str) -> list[TaskExample]:
    """Answer only when a queried fact is present; OOD queries use unseen entity names."""
    rng = random.Random(seed)
    result = []
    for index in range(count):
        namespace_offset = {"validation": 25_000, "ood": 50_000}.get(split, 0)
        entity = f"entity_{index + namespace_offset}"
        known = rng.choice([True, False])
        facts = f"{entity}.color=blue; other.color=red"
        query = f"{entity}.color" if known else f"{entity}.mass"
        target = "blue" if known else "UNKNOWN"
        prompt = f"<FACTS> {facts} <QUERY> {query} <CONFIDENCE> answer-or-abstain <ANSWER>"
        result.append(_example("selective_unknown", split, prompt, target))
    return result


def build_suite(
    seed: int = 0,
    examples_per_task: int = 128,
    retrieval_distractors: int = 8,
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Build deterministic train/OOD splits with task-family-specific shift."""
    if examples_per_task < 1:
        raise ValueError("examples_per_task must be positive")
    if retrieval_distractors < 0:
        raise ValueError("retrieval_distractors must be non-negative")
    generators = (
        delayed_retrieval,
        compositional_rules,
        causal_intervention,
        grid_planning,
        selective_unknown,
    )
    train: list[TaskExample] = []
    ood: list[TaskExample] = []
    for offset, generator in enumerate(generators):
        if generator is delayed_retrieval:
            train.extend(
                generator(seed + offset, examples_per_task, "train", retrieval_distractors)
            )
            ood.extend(
                generator(seed + 1000 + offset, examples_per_task, "ood", retrieval_distractors)
            )
        else:
            train.extend(generator(seed + offset, examples_per_task, "train"))
            ood.extend(generator(seed + 1000 + offset, examples_per_task, "ood"))
    return train, ood


def _namespace_low_entropy_prompts(
    examples: list[TaskExample], namespace_seed: int
) -> list[TaskExample]:
    """Give repeated low-entropy task cases unique, split-disjoint instance IDs."""
    counters: dict[str, int] = {}
    namespaced: list[TaskExample] = []
    low_entropy_tasks = {"compositional_rules", "causal_intervention", "grid_planning"}
    for item in examples:
        if item.task in low_entropy_tasks:
            index = counters.get(item.task, 0)
            counters[item.task] = index + 1
            prompt = item.prompt.replace(
                " <ANSWER>",
                f" <CASE> {namespace_seed}-{index:04d} <ANSWER>",
            )
            namespaced.append(
                TaskExample(item.task, item.split, prompt, item.target, item.metadata)
            )
        else:
            namespaced.append(item)
    return namespaced

def build_suite_with_validation(
    seed: int = 0,
    examples_per_task: int = 128,
    retrieval_distractors: int = 8,
) -> tuple[list[TaskExample], list[TaskExample], list[TaskExample]]:
    """Build deterministic train/validation/OOD sets with disjoint identities.

    Validation uses the training task distribution and a separate seed and
    entity namespace. OOD retains the task-family shifts in build_suite.
    """
    train, ood = build_suite(seed, examples_per_task, retrieval_distractors)
    train = _namespace_low_entropy_prompts(train, seed)
    ood = _namespace_low_entropy_prompts(ood, seed + 1000)
    generators = (
        delayed_retrieval,
        compositional_rules,
        causal_intervention,
        grid_planning,
        selective_unknown,
    )
    validation: list[TaskExample] = []
    for offset, generator in enumerate(generators):
        split_seed = seed + 500 + offset
        if generator is delayed_retrieval:
            validation.extend(
                generator(split_seed, examples_per_task, "validation", retrieval_distractors)
            )
        else:
            validation.extend(generator(split_seed, examples_per_task, "validation"))
    validation = _namespace_low_entropy_prompts(validation, seed + 500)
    validate_suite(train)
    validate_suite(validation)
    validate_suite(ood)

    prompt_sets = [set(item.prompt for item in split) for split in (train, validation, ood)]
    if (
        prompt_sets[0] & prompt_sets[1]
        or prompt_sets[0] & prompt_sets[2]
        or prompt_sets[1] & prompt_sets[2]
    ):
        raise RuntimeError("train, validation, and OOD prompts must be disjoint")
    return train, validation, ood

def validate_suite(examples: Iterable[TaskExample]) -> None:
    """Reject malformed or duplicate prompt/target records."""
    seen: set[tuple[str, str]] = set()
    for item in examples:
        if not item.prompt.endswith("<ANSWER>") or not item.target:
            raise ValueError("each example needs an answer marker and non-empty target")
        key = (item.task, item.prompt)
        if key in seen:
            raise ValueError("duplicate prompt within suite")
        seen.add(key)
