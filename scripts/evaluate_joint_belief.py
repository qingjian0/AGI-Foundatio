"""Run a deterministic joint state/model belief diagnostic for UAGI-029."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agi_ai.bayes_adaptive import (
    FiniteDynamicsModel,
    JointStateModelBeliefFilter,
)


def evaluate_joint_belief() -> dict[str, Any]:
    """Measure model posterior update and uncertainty decomposition."""
    states = ("start", "x", "y")
    emissions = {
        "start": {"start": 1.0},
        "x": {"x": 1.0},
        "y": {"y": 1.0},
    }
    models = (
        FiniteDynamicsModel(
            "A",
            {
                ("start", "move"): {"x": 0.8, "y": 0.2},
                ("x", "move"): {"x": 1.0},
                ("y", "move"): {"y": 1.0},
            },
            emissions,
        ),
        FiniteDynamicsModel(
            "B",
            {
                ("start", "move"): {"x": 0.2, "y": 0.8},
                ("x", "move"): {"x": 1.0},
                ("y", "move"): {"y": 1.0},
            },
            emissions,
        ),
    )
    tracker = JointStateModelBeliefFilter(
        states=states,
        models=models,
        prior={("start", "A"): 0.5, ("start", "B"): 0.5},
    )
    initial = tracker.snapshot()
    final = tracker.update("move", "x")
    model_id, model_probability = tracker.most_likely_model()
    return {
        "benchmark": "UAGI-029 finite joint state-model belief",
        "assumptions": [
            "finite known state and observation alphabets",
            "candidate model family supplied in advance",
            "static model identity within one episode",
            "exact transition and emission tables per candidate",
        ],
        "metrics": {
            "initial_model_entropy_nats": initial.model_entropy_nats,
            "initial_state_entropy_nats": initial.state_entropy_nats,
            "final_model_entropy_nats": final.model_entropy_nats,
            "final_state_entropy_nats": final.state_entropy_nats,
            "final_joint_entropy_nats": final.joint_entropy_nats,
            "final_state_model_mutual_information_nats":
                final.state_model_mutual_information_nats,
            "map_model": model_id,
            "map_model_probability": model_probability,
            "posterior": [
                {"state": str(state), "model": model, "probability": probability}
                for (state, model), probability in final.probabilities
            ],
        },
        "interpretation": (
            "An x observation after move updates the candidate model posterior "
            "from 0.5/0.5 to 0.8/0.2. This is exact Bayesian selection within "
            "the supplied two-model family, not open-ended dynamics discovery."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    report = evaluate_joint_belief()
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
