"""Deterministic synthetic cognitive benchmark generators.

These tasks measure narrow operational skills, not general intelligence.
Every example is a prompt/completion pair encoded as ordinary UTF-8 text.
"""
from __future__ import annotations

import json
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import product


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


def build_copy_suite(
    seed: int = 0, examples_per_split: int = 16
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Build short copy examples with shared symbols and disjoint payload sequences."""
    if examples_per_split < 1 or examples_per_split > 288:
        raise ValueError("examples_per_split must be in [1, 288]")

    alphabet = "ABCDWXYZ"
    payloads = [
        "".join(chars)
        for length in (2, 3)
        for chars in product(alphabet, repeat=length)
    ]
    rng = random.Random(seed)
    rng.shuffle(payloads)
    remaining = list(payloads)

    def take_symbol_cover(pool: list[str], count: int, salt: int) -> list[str]:
        # For multi-example probes, make symbol coverage explicit so OOD is
        # not accidentally an unseen-token test. Tiny one-example historical
        # probes retain their original single-sample semantics.
        if count < 3:
            chosen = pool[:count]
        else:
            chosen = []
            uncovered = set(alphabet)
            while uncovered and len(chosen) < count:
                best = max(pool, key=lambda value: (len(set(value) & uncovered), -pool.index(value)))
                chosen.append(best)
                uncovered.difference_update(best)
                pool.remove(best)
            if uncovered:
                raise ValueError("examples_per_split is too small to cover the alphabet")
            chosen.extend(pool[: count - len(chosen)])
        return chosen

    train_pool = list(remaining)
    train_payloads = take_symbol_cover(train_pool, examples_per_split, seed)
    train_set = set(train_payloads)
    ood_pool = [value for value in remaining if value not in train_set]
    random.Random(seed + 1000).shuffle(ood_pool)
    ood_payloads = take_symbol_cover(ood_pool, examples_per_split, seed + 1000)

    def make_split(split: str, values: list[str]) -> list[TaskExample]:
        return [
            _example(
                "copy",
                split,
                f"<COPY> {payload} <ANSWER>",
                payload,
                length=str(len(payload)),
            )
            for payload in values
        ]

    return make_split("train", train_payloads), make_split("ood", ood_payloads)



def build_symbol_copy_suite(
    seed: int = 0, ood_examples: int = 24
) -> tuple[list[TaskExample], list[TaskExample]]:
    """Train on variable-length copies; hold out disjoint sequences over seen symbols."""
    if ood_examples < 1 or ood_examples > 288:
        raise ValueError("ood_examples must be in [1, 288]")
    alphabet = "ABCDWXYZ"
    # Single-symbol examples guarantee vocabulary coverage. Multi-symbol train
    # examples teach the decoder that outputs can continue beyond one byte and
    # expose EOS at multiple target lengths.
    train = [
        _example("symbol_copy", "train", f"<COPY> {symbol} <ANSWER>", symbol,
                 length="1", regime="single_symbol")
        for symbol in alphabet
    ]
    sequences_by_length = {
        length: [
            "".join(chars)
            for chars in product(alphabet, repeat=length)
        ]
        for length in (2, 3, 4)
    }
    rng = random.Random(seed)
    for values in sequences_by_length.values():
        rng.shuffle(values)
    train_sequences = (
        sequences_by_length[2][:22]
        + sequences_by_length[3][:21]
        + sequences_by_length[4][:21]
    )
    remaining = (
        sequences_by_length[2][22:]
        + sequences_by_length[3][21:]
        + sequences_by_length[4][21:]
    )
    rng.shuffle(train_sequences)
    rng.shuffle(remaining)
    ood_sequences = remaining[:ood_examples]
    train.extend(
        _example("symbol_copy", "train", f"<COPY> {payload} <ANSWER>", payload,
                 length=str(len(payload)), regime="multi_symbol")
        for payload in train_sequences
    )
    ood = [
        _example("symbol_copy", "ood", f"<COPY> {payload} <ANSWER>", payload,
                 length=str(len(payload)), regime="heldout_composition")
        for payload in ood_sequences
    ]
    return train, ood

def delayed_retrieval(seed: int, count: int, split: str) -> list[TaskExample]:
    """Remember a key/value across distractors; eval uses unseen key/value pairs."""
    rng = random.Random(seed)
    result = []
    for index in range(count):
        key_offset = 1000 if split == "ood" else 0
        # Keep train/OOD key widths identical; only the identifier range is held out.
        key = f"K{index + key_offset:04d}"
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



def delayed_retrieval_v2(seed: int, count: int, split: str) -> list[TaskExample]:
    """Matched-distribution delayed retrieval with compact prompts that fit 128-byte contexts."""
    if split not in {"train", "ood"}:
        raise ValueError("split must be train or ood")
    if count < 1 or count > 4000:
        raise ValueError("count must be in [1, 4000]")
    base_seed = seed - 1000 if split == "ood" else seed
    key_pool = random.Random(base_seed + 99173).sample(range(10000), count * 2)
    value_pool = random.Random(base_seed + 44221).sample(range(100000, 999999), count * 2)
    offset = count if split == "ood" else 0
    rng = random.Random(seed)
    result = []
    for index in range(count):
        key = f"K{key_pool[offset + index]:04d}"
        value = f"V{value_pool[offset + index]:06d}"
        distractors = [f"D{n}={rng.randrange(100000, 999999):06d}" for n in range(8)]
        facts = [f"{key}={value}", *distractors]
        rng.shuffle(facts)
        prompt = "<F>" + ";".join(facts) + f";Q={key} <ANSWER>"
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
        entity = f"entity_{index + (50000 if split == 'ood' else 0)}"
        known = rng.choice([True, False])
        facts = f"{entity}.color=blue; other.color=red"
        query = f"{entity}.color" if known else f"{entity}.mass"
        target = "blue" if known else "UNKNOWN"
        prompt = f"<FACTS> {facts} <QUERY> {query} <CONFIDENCE> answer-or-abstain <ANSWER>"
        result.append(_example("selective_unknown", split, prompt, target))
    return result


def build_suite(seed: int = 0, examples_per_task: int = 128) -> tuple[list[TaskExample], list[TaskExample]]:
    """Build deterministic train/OOD splits with task-family-specific shift."""
    if examples_per_task < 1:
        raise ValueError("examples_per_task must be positive")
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
        train.extend(generator(seed + offset, examples_per_task, "train"))
        ood.extend(generator(seed + 1000 + offset, examples_per_task, "ood"))
    return train, ood



def build_suite_v2(seed: int = 0, examples_per_task: int = 128) -> tuple[list[TaskExample], list[TaskExample]]:
    """Build benchmark v0.2 with matched-distribution, context-safe delayed retrieval."""
    if examples_per_task < 1:
        raise ValueError("examples_per_task must be positive")
    generators = (
        delayed_retrieval_v2,
        compositional_rules,
        causal_intervention,
        grid_planning,
        selective_unknown,
    )
    train: list[TaskExample] = []
    ood: list[TaskExample] = []
    for offset, generator in enumerate(generators):
        train.extend(generator(seed + offset, examples_per_task, "train"))
        ood.extend(generator(seed + 1000 + offset, examples_per_task, "ood"))
    for examples in (train, ood):
        if any(not item.prompt.endswith("<ANSWER>") or not item.target for item in examples):
            raise ValueError("benchmark v0.2 generated a malformed example")
    return train, ood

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
