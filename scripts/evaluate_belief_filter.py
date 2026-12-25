"""Run a deterministic hidden-phase inference benchmark for UAGI-028."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from agi_ai.belief_state import build_gridworld_belief_filter
from agi_ai.world_model import GridWorld, WorldSpec, WorldState


def evaluate_hidden_phase_filter() -> dict[str, Any]:
    """Evaluate phase inference in a tiny known-dynamics partially observed world."""
    world = GridWorld(
        WorldSpec(
            width=4,
            height=2,
            moving_obstacle_path=((2, 0), (3, 1)),
            goal_position=(3, 0),
        ),
        observation_radius=0,
    )
    results = []
    for initial_phase in range(world.spec.period):
        tracker = build_gridworld_belief_filter(world)
        prior = {
            WorldState(0, 0, phase, False): 1.0 / world.spec.period
            for phase in range(world.spec.period)
        }
        tracker.reset(prior)
        actual = WorldState(0, 0, initial_phase, False)
        entropy_trace = [tracker.snapshot().entropy_nats]
        for action in ("RIGHT", "RIGHT"):
            transition = world.step(actual, action)
            actual = transition.next_state
            tracker.update(action, transition.observation)
            entropy_trace.append(tracker.snapshot().entropy_nats)

        phase_probabilities: dict[int, float] = {}
        for state, probability in tracker.belief.items():
            phase_probabilities[state.phase] = (
                phase_probabilities.get(state.phase, 0.0) + probability
            )
        inferred_phase = max(phase_probabilities, key=phase_probabilities.get)
        results.append(
            {
                "initial_phase": initial_phase,
                "final_phase": actual.phase,
                "inferred_final_phase": inferred_phase,
                "correct_phase_probability": phase_probabilities.get(actual.phase, 0.0),
                "entropy_trace_nats": entropy_trace,
                "final_entropy_nats": tracker.snapshot().entropy_nats,
            }
        )

    accuracy = sum(
        item["inferred_final_phase"] == item["final_phase"] for item in results
    ) / len(results)
    mean_correct_probability = sum(
        item["correct_phase_probability"] for item in results
    ) / len(results)
    mean_final_entropy = sum(
        item["final_entropy_nats"] for item in results
    ) / len(results)
    return {
        "benchmark": "UAGI-028 exact finite-state hidden-phase inference",
        "world_family": "2-phase deterministic moving-obstacle grid",
        "episodes": len(results),
        "actions_per_episode": 2,
        "known_dynamics_assumption": True,
        "agent_observations": "position-only local observation (radius=0)",
        "metrics": {
            "final_phase_accuracy": accuracy,
            "mean_probability_on_true_phase": mean_correct_probability,
            "mean_final_belief_entropy_nats": mean_final_entropy,
            "initial_belief_entropy_nats": math.log(world.spec.period),
        },
        "episodes_detail": results,
        "interpretation": (
            "This verifies exact Bayesian filtering when the finite transition and "
            "observation model is known. It is an oracle-model baseline, not evidence "
            "that the agent can learn the world model or generalize to new worlds."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    report = evaluate_hidden_phase_filter()
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
