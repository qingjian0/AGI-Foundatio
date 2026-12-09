"""Evaluate reactive and finite-history lookup baselines on UAGI-027 datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agi_ai.observation_model import (
    AgentEvent,
    HistoryLookupModel,
    ObservationLookupModel,
)
from agi_ai.world_model import Observation


def _observation_from_dict(value: dict[str, Any]) -> Observation:
    position = value["position"]
    return Observation(
        position=(int(position[0]), int(position[1])),
        local_cells=tuple(int(tile) for tile in value["local_cells"]),
        key_collected=bool(value["key_collected"]),
        radius=int(value["radius"]),
    )


def _history_from_record(record: dict[str, Any]) -> tuple[AgentEvent, ...]:
    events = []
    for item in record["agent_input"]["history"]:
        events.append(
            AgentEvent(
                observation=_observation_from_dict(item["observation"]),
                previous_action=item["previous_action"],
                reward=float(item["reward"]),
                done=bool(item["done"]),
            )
        )
    return tuple(events)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _score_predictions(
    predictions: list[tuple[Observation | None, float]],
    targets: list[Observation],
) -> dict[str, float | int]:
    if len(predictions) != len(targets):
        raise ValueError("prediction and target counts must match")
    covered = [
        (prediction, confidence, target)
        for (prediction, confidence), target in zip(predictions, targets, strict=True)
        if prediction is not None
    ]
    correct = sum(prediction == target for prediction, _, target in covered)
    total = len(targets)
    return {
        "examples": total,
        "covered": len(covered),
        "coverage": len(covered) / total if total else 0.0,
        "correct": correct,
        "overall_accuracy": correct / total if total else 0.0,
        "accuracy_on_covered": correct / len(covered) if covered else 0.0,
        "mean_confidence_on_covered": (
            sum(confidence for _, confidence, _ in covered) / len(covered)
            if covered
            else 0.0
        ),
    }


def evaluate_observation_dataset(data_dir: str | Path) -> dict[str, Any]:
    """Train lookup baselines on train only and score each held-out split."""
    root = Path(data_dir)
    train_records = _read_jsonl(root / "train.jsonl")
    if not train_records:
        raise ValueError("train.jsonl must contain at least one example")

    reactive = ObservationLookupModel()
    history_model = HistoryLookupModel()
    for record in train_records:
        history = _history_from_record(record)
        action = str(record["agent_input"]["action"])
        target = _observation_from_dict(record["target_observation"])
        reactive.update(history[-1].observation, action, target)
        history_model.update(history, action, target)

    results: dict[str, Any] = {}
    for split in ("train", "dev", "test", "ood_size", "ood_density", "ood_combined"):
        records = train_records if split == "train" else _read_jsonl(root / f"{split}.jsonl")
        reactive_predictions = []
        history_predictions = []
        targets = []
        for record in records:
            history = _history_from_record(record)
            action = str(record["agent_input"]["action"])
            target = _observation_from_dict(record["target_observation"])
            reactive_prediction = reactive.predict(history[-1].observation, action)
            history_prediction = history_model.predict(history, action)
            reactive_predictions.append(
                (
                    reactive_prediction.observation if reactive_prediction else None,
                    reactive_prediction.confidence if reactive_prediction else 0.0,
                )
            )
            history_predictions.append(
                (
                    history_prediction.observation if history_prediction else None,
                    history_prediction.confidence if history_prediction else 0.0,
                )
            )
            targets.append(target)

        results[split] = {
            "reactive_observation_lookup": _score_predictions(
                reactive_predictions, targets
            ),
            "finite_history_lookup": _score_predictions(
                history_predictions, targets
            ),
        }

    return {
        "benchmark": "UAGI-027 observation-only lookup baseline",
        "training_examples": len(train_records),
        "reactive_training_transitions": reactive.transition_count(),
        "history_training_transitions": history_model.transition_count(),
        "splits": results,
        "interpretation": (
            "Lookup baselines measure exact-context coverage and prediction on "
            "held-out worlds. They do not establish neural belief inference, "
            "multi-step planning, or general world-model capability."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    report = evaluate_observation_dataset(args.data_dir)
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
