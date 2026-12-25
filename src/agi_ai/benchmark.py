"""Deterministic synthetic cognitive benchmark generators.

These tasks measure narrow operational skills, not general intelligence.
Every example is a prompt/completion pair encoded as ordinary UTF-8 text.
"""
from __future__ import annotations

import json
import random
from collections import deque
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


def _shortest_grid_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    width: int,
    height: int,
    obstacles: set[tuple[int, int]],
) -> str:
    """Return a shortest path with deterministic tie-breaking."""
    queue = deque([start])
    parents: dict[tuple[int, int], tuple[tuple[int, int], str] | None] = {start: None}
    moves = ((1, 0, "R"), (-1, 0, "L"), (0, 1, "D"), (0, -1, "U"))
    while queue:
        current = queue.popleft()
        if current == goal:
            actions = []
            while parents[current] is not None:
                previous, action = parents[current]
                actions.append(action)
                current = previous
            return "".join(reversed(actions)) or "STAY"
        for dx, dy, action in moves:
            candidate = (current[0] + dx, current[1] + dy)
            if (
                0 <= candidate[0] < width
                and 0 <= candidate[1] < height
                and candidate not in obstacles
                and candidate not in parents
            ):
                parents[candidate] = (current, action)
                queue.append(candidate)
    raise ValueError("grid generator produced an unreachable goal")


def grid_planning(seed: int, count: int, split: str) -> list[TaskExample]:
    """Shortest path with obstacles; OOD uses larger maps and denser layouts."""
    rng = random.Random(seed)
    result = []
    for index in range(count):
        if split == "ood":
            width, height = 8 + index, 5 + (index % 5)
            obstacle_count = 3 + (index % 5)
        else:
            width, height = 3 + index, 3 + (index % 4)
            obstacle_count = 1 + (index % 2)
        origin = (rng.randrange(1_000_000), rng.randrange(1_000_000))
        start_local = (rng.randrange(width), rng.randrange(height))
        goal_local = (rng.randrange(width), rng.randrange(height))
        while goal_local == start_local:
            goal_local = (rng.randrange(width), rng.randrange(height))

        candidates = [
            (x, y)
            for x in range(width)
            for y in range(height)
            if (x, y) not in {start_local, goal_local}
        ]
        path = ""
        obstacles: set[tuple[int, int]] = set()
        for _ in range(64):
            obstacles = set(
                rng.sample(candidates, min(obstacle_count, len(candidates)))
            )
            try:
                path = _shortest_grid_path(
                    start_local, goal_local, width, height, obstacles
                )
                break
            except ValueError:
                continue
        if not path:
            obstacles = set()
            path = _shortest_grid_path(
                start_local, goal_local, width, height, obstacles
            )
        start = (origin[0] + start_local[0], origin[1] + start_local[1])
        goal = (origin[0] + goal_local[0], origin[1] + goal_local[1])
        obstacle_text = "|".join(
            f"{origin[0] + x},{origin[1] + y}" for x, y in sorted(obstacles)
        ) or "none"
        prompt = (
            f"<GRID> origin={origin[0]},{origin[1]}; width={width}; height={height}; "
            f"obstacles={obstacle_text}; start={start[0]},{start[1]}; "
            f"goal={goal[0]},{goal[1]} "
            "<GOAL> shortest action sequence <ANSWER>"
        )
        result.append(_example("grid_planning", split, prompt, path))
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


def sequential_transition(seed: int, count: int, split: str) -> list[TaskExample]:
    """Track a finite-state counter through action sequences; OOD length is held out."""
    rng = random.Random(seed)
    operations = ("INC", "DEC", "XOR1", "DOUBLE")
    result = []
    for index in range(count):
        state = rng.randrange(16)
        initial = state
        state_name = f"counter_{rng.randrange(1_000_000_000)}"
        length = 6 + (index % 3) if split == "ood" else 2 + (index % 3)
        sequence = [rng.choice(operations) for _ in range(length)]
        for operation in sequence:
            if operation == "INC":
                state = (state + 1) % 16
            elif operation == "DEC":
                state = (state - 1) % 16
            elif operation == "XOR1":
                state ^= 1
            else:
                state = (state * 2) % 16
        prompt = (
            f"<STATE> {state_name}={initial} mod=16 "
            f"<ACTIONS> {';'.join(sequence)} "
            f"<QUERY> final value of {state_name} after all actions <ANSWER>"
        )
        result.append(
            _example(
                "sequential_transition",
                split,
                prompt,
                str(state),
                sequence_length=str(length),
            )
        )
    return result


GENERATORS = (
    delayed_retrieval,
    compositional_rules,
    causal_intervention,
    grid_planning,
    selective_unknown,
    sequential_transition,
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


def paired_retrieval(seed: int) -> tuple[list[TaskExample], list[TaskExample]]:
    """Four maps per split, two different queries per map, no shared keys or values."""
    keys = random.Random(seed).sample(range(1000, 10000), 72)
    values = random.Random(seed + 1).sample(range(100000, 1000000), 72)
    splits: list[list[TaskExample]] = [[], []]
    for side, split in enumerate(("train", "ood")):
        rng = random.Random(seed + 2 + side)
        for group in range(4):
            start = 36 * side + 9 * group
            facts = [(f"K{keys[i]}", f"V{values[i]}") for i in range(start, start + 9)]
            prefix = "<FACTS> " + " ; ".join(f"{k}={v}" for k, v in facts)
            for key, value in rng.sample(facts, 2):
                prompt = prefix + " <QUERY> retrieve " + key + " <ANSWER>"
                splits[side].append(_example("paired_retrieval", split, prompt, value, key=key))
    return splits[0], splits[1]
