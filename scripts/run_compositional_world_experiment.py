"""Run a deterministic multi-seed held-out composition test for UAGI-020."""
# ruff: noqa: I001
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import random
import statistics
import typing

import agi_ai.compositional_learner
import agi_ai.compositional_world


VARIABLES = ("at_door", "door_open", "key_owned", "power_on", "alarm_on")


def _state(bits: tuple[bool, ...]) -> agi_ai.compositional_world.WorldState:
    return agi_ai.compositional_world.WorldState.from_mapping(dict(zip(VARIABLES, bits, strict=True)))


def _transition(state: agi_ai.compositional_world.WorldState) -> agi_ai.compositional_world.WorldState:
    values = state.as_dict()
    if values["key_owned"] and values["at_door"]:
        values["door_open"] = True
    return agi_ai.compositional_world.WorldState.from_mapping(values)


def run_seed(seed: int, train_fraction: float = 0.75, *, prefer_simple: bool = False) -> dict[str, typing.Any]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between zero and one")
    states = [_state(bits) for bits in itertools.product((False, True), repeat=len(VARIABLES))]
    random.Random(seed).shuffle(states)
    split = int(len(states) * train_fraction)
    train_states, test_states = states[:split], states[split:]

    learner = agi_ai.compositional_learner.OnlineMechanismLearner(VARIABLES, prefer_simple=prefer_simple)
    for before in train_states:
        learner.observe(before, "open_door", _transition(before))

    covered = 0
    correct = 0
    no_change_correct = 0
    for before in test_states:
        expected = _transition(before)
        prediction = learner.predict(before, "open_door")
        if prediction is not None:
            covered += 1
            correct += int(prediction == expected)
        no_change_correct += int(before == expected)

    return {
        "seed": seed,
        "train_examples": len(train_states),
        "test_examples": len(test_states),
        "covered": covered,
        "coverage": covered / len(test_states),
        "accuracy_on_covered": correct / covered if covered else 0.0,
        "unconditional_exact_match": correct / len(test_states),
        "no_change_baseline_accuracy": no_change_correct / len(test_states),
        "oracle_accuracy": 1.0,
        "candidate_hypotheses_per_output": learner.candidate_count(
            "open_door", "door_open"
        ),
    }


def run_experiment(seeds: list[int], train_fraction: float = 0.75, *, prefer_simple: bool = False) -> dict[str, typing.Any]:
    if not seeds:
        raise ValueError("at least one seed is required")
    results = [run_seed(seed, train_fraction, prefer_simple=prefer_simple) for seed in seeds]
    return {
        "experiment": "uagi-020-held-out-compositional-mechanism-v1",
        "variables": list(VARIABLES),
        "mechanism": "door_open := door_open OR (key_owned AND at_door)",
        "train_fraction": train_fraction,
        "prefer_simple": prefer_simple,
        "seeds": seeds,
        "mean_coverage": statistics.mean(item["coverage"] for item in results),
        "mean_unconditional_exact_match": statistics.mean(
            item["unconditional_exact_match"] for item in results
        ),
        "mean_no_change_baseline_accuracy": statistics.mean(
            item["no_change_baseline_accuracy"] for item in results
        ),
        "per_seed": results,
        "interpretation": (
            "Synthetic finite-state system-identification result only. "
            "Abstentions count as incorrect in unconditional exact match."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=17)
    parser.add_argument("--train-fraction", type=float, default=0.75)
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("uagi-020-compositional.json"))
    parser.add_argument("--prefer-simple", action="store_true")
    args = parser.parse_args()
    if args.seeds < 1:
        raise SystemExit("--seeds must be positive")
    result = run_experiment(
        list(range(args.seed_start, args.seed_start + args.seeds)),
        args.train_fraction, prefer_simple=args.prefer_simple,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_seed"}, indent=2))


if __name__ == "__main__":
    main()
