"""Run deterministic observable-quotient diagnostics for UAGI-028A."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from agi_ai.belief_state import (
    FiniteBeliefFilter,
    compute_observable_quotient,
)


def evaluate_observable_quotient() -> dict[str, Any]:
    """Measure nuisance-state merging and multi-step distinguishability."""
    nuisance_states = ("a0", "a1", "b0", "b1")
    nuisance_actions = ("wait",)
    nuisance_transitions = {
        (state, action): {state: 1.0}
        for state in nuisance_states
        for action in nuisance_actions
    }
    nuisance_emissions = {
        "a0": {"red": 1.0},
        "a1": {"red": 1.0},
        "b0": {"blue": 1.0},
        "b1": {"blue": 1.0},
    }
    nuisance_quotient = compute_observable_quotient(
        states=nuisance_states,
        actions=nuisance_actions,
        transitions=nuisance_transitions,
        emissions=nuisance_emissions,
    )
    nuisance_filter = FiniteBeliefFilter(
        states=nuisance_states,
        transitions=nuisance_transitions,
        emissions=nuisance_emissions,
        prior={state: 0.25 for state in nuisance_states},
    )
    quotient_information_gain = nuisance_filter.expected_quotient_information_gain(
        "wait", nuisance_quotient
    )

    sequence_states = ("x", "y", "x2", "y2")
    sequence_actions = ("probe", "wait")
    sequence_transitions = {
        ("x", "probe"): {"x2": 1.0},
        ("y", "probe"): {"y2": 1.0},
        ("x2", "probe"): {"x2": 1.0},
        ("y2", "probe"): {"y2": 1.0},
        ("x", "wait"): {"x": 1.0},
        ("y", "wait"): {"y": 1.0},
        ("x2", "wait"): {"x2": 1.0},
        ("y2", "wait"): {"y2": 1.0},
    }
    sequence_emissions = {
        "x": {"start": 1.0},
        "y": {"start": 1.0},
        "x2": {"red": 1.0},
        "y2": {"blue": 1.0},
    }
    sequence_quotient = compute_observable_quotient(
        states=sequence_states,
        actions=sequence_actions,
        transitions=sequence_transitions,
        emissions=sequence_emissions,
    )
    return {
        "benchmark": "UAGI-028A observable quotient diagnostics",
        "nuisance_case": {
            "latent_state_count": len(nuisance_states),
            "observable_class_count": len(nuisance_quotient.classes),
            "nuisance_pairs_merged": (
                nuisance_quotient.state_to_class["a0"]
                == nuisance_quotient.state_to_class["a1"]
                and nuisance_quotient.state_to_class["b0"]
                == nuisance_quotient.state_to_class["b1"]
            ),
            "quotient_information_gain_nats": quotient_information_gain,
            "expected_quotient_information_gain_nats": math.log(2),
        },
        "multi_step_case": {
            "latent_state_count": len(sequence_states),
            "observable_class_count": len(sequence_quotient.classes),
            "initially_aliased_states_separated_by_action_sequence": (
                sequence_quotient.state_to_class["x"]
                != sequence_quotient.state_to_class["y"]
            ),
        },
        "interpretation": (
            "The quotient merges states with identical current and all future "
            "action-conditioned observation laws, while preserving distinctions "
            "that become observable after an action. This is a finite deterministic "
            "diagnostic, not a learned representation result."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    report = evaluate_observable_quotient()
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
