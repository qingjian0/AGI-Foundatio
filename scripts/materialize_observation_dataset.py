"""Materialize topology-disjoint observation-only world-model datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import deque
from pathlib import Path
from typing import Any

from agi_ai.world_model import ACTIONS, Coordinate, GridWorld, Observation, WorldSpec

GENERATOR_VERSION = "uagi-027-observation-dataset-v2"
SPLIT_CONFIG = {
    "train": (6, 6, 3),
    "dev": (6, 6, 3),
    "test": (6, 6, 3),
    "ood_size": (8, 8, 5),
    "ood_density": (6, 6, 9),
    "ood_combined": (8, 8, 16),
}
SPLITS = tuple(SPLIT_CONFIG)
_SPLIT_OFFSETS = {
    "train": 0,
    "dev": 100_003,
    "test": 200_003,
    "ood_size": 300_007,
    "ood_density": 400_009,
    "ood_combined": 500_009,
}


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json_bytes(records: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    ).encode("utf-8")


def _serialize_observation(observation: Observation) -> dict[str, Any]:
    return {
        "position": list(observation.position),
        "local_cells": list(observation.local_cells),
        "key_collected": observation.key_collected,
        "radius": observation.radius,
    }


def _serialize_hidden_state(state: Any) -> dict[str, Any]:
    return {
        "x": state.x,
        "y": state.y,
        "phase": state.phase,
        "key_collected": state.key_collected,
    }


def _topology_payload(spec: WorldSpec, observation_radius: int) -> dict[str, Any]:
    return {
        "width": spec.width,
        "height": spec.height,
        "static_obstacles": [list(cell) for cell in sorted(spec.static_obstacles)],
        "key_position": list(spec.key_position) if spec.key_position else None,
        "door_position": list(spec.door_position) if spec.door_position else None,
        "goal_position": list(spec.goal_position),
        "moving_obstacle_path": [list(cell) for cell in spec.moving_obstacle_path],
        "observation_radius": observation_radius,
    }


def _topology_id(spec: WorldSpec, observation_radius: int) -> str:
    payload = json.dumps(
        _topology_payload(spec, observation_radius), sort_keys=True
    ).encode("utf-8")
    return _sha256(payload)


def _is_reachable(
    width: int,
    height: int,
    obstacles: frozenset[Coordinate],
    start: Coordinate,
    goal: Coordinate,
) -> bool:
    queue = deque([start])
    visited = {start}
    deltas = ((0, -1), (0, 1), (-1, 0), (1, 0))
    while queue:
        x, y = queue.popleft()
        if (x, y) == goal:
            return True
        for dx, dy in deltas:
            candidate = (x + dx, y + dy)
            if (
                0 <= candidate[0] < width
                and 0 <= candidate[1] < height
                and candidate not in obstacles
                and candidate not in visited
            ):
                visited.add(candidate)
                queue.append(candidate)
    return False


def _make_world(
    seed: int,
    *,
    width: int,
    height: int,
    obstacle_count: int,
    observation_radius: int,
) -> WorldSpec:
    rng = random.Random(seed)
    start = (0, 0)
    goal = (width - 1, height - 1)
    candidates = [
        (x, y)
        for y in range(height)
        for x in range(width)
        if (x, y) not in {start, goal}
    ]
    for _ in range(256):
        obstacles = frozenset(rng.sample(candidates, min(obstacle_count, len(candidates))))
        if not _is_reachable(width, height, obstacles, start, goal):
            continue
        moving_candidates = [
            cell for cell in candidates if cell not in obstacles
        ]
        if len(moving_candidates) < 2:
            continue
        moving_path = tuple(rng.sample(moving_candidates, 2))
        return WorldSpec(
            width=width,
            height=height,
            static_obstacles=obstacles,
            goal_position=goal,
            moving_obstacle_path=moving_path,
        )
    raise RuntimeError(f"could not generate a reachable world from seed {seed}")


def _split_world_specs(
    *,
    seed: int,
    worlds_per_split: int,
    observation_radius: int,
) -> dict[str, list[tuple[str, WorldSpec]]]:
    result: dict[str, list[tuple[str, WorldSpec]]] = {}
    seen_topologies: set[str] = set()
    for split in SPLITS:
        width, height, obstacle_count = SPLIT_CONFIG[split]
        worlds: list[tuple[str, WorldSpec]] = []
        for index in range(worlds_per_split):
            spec = None
            topology_id = ""
            for attempt in range(512):
                world_seed = seed + _SPLIT_OFFSETS[split] + index * 10_007 + attempt
                candidate = _make_world(
                    world_seed,
                    width=width,
                    height=height,
                    obstacle_count=obstacle_count,
                    observation_radius=observation_radius,
                )
                candidate_id = _topology_id(candidate, observation_radius)
                if candidate_id not in seen_topologies:
                    spec = candidate
                    topology_id = candidate_id
                    break
            if spec is None:
                raise RuntimeError(f"could not create unique topology for {split}[{index}]")
            seen_topologies.add(topology_id)
            worlds.append((topology_id, spec))
        result[split] = worlds
    return result


def materialize_observation_dataset(
    output_dir: str | Path,
    *,
    seed: int = 0,
    worlds_per_split: int = 8,
    steps_per_world: int = 64,
    history_length: int = 8,
    observation_radius: int = 1,
) -> dict[str, Any]:
    """Write agent inputs, targets, evaluator-only labels, and provenance manifest."""
    if worlds_per_split < 1 or steps_per_world < 1 or history_length < 1:
        raise ValueError("worlds, steps, and history length must be positive")
    if observation_radius < 0:
        raise ValueError("observation_radius must be non-negative")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    worlds = _split_world_specs(
        seed=seed,
        worlds_per_split=worlds_per_split,
        observation_radius=observation_radius,
    )

    split_manifest: dict[str, Any] = {}
    all_topology_ids: set[str] = set()
    for split in SPLITS:
        records: list[dict[str, Any]] = []
        evaluator_labels: list[dict[str, Any]] = []
        topology_metadata: list[dict[str, Any]] = []
        for world_index, (topology_id, spec) in enumerate(worlds[split]):
            if topology_id in all_topology_ids:
                raise ValueError("topology overlap across splits")
            all_topology_ids.add(topology_id)
            world = GridWorld(spec, observation_radius=observation_radius)
            state = world.initial_state()
            initial_observation = world.observe(state)
            history: deque[dict[str, Any]] = deque(
                [{
                    "observation": _serialize_observation(initial_observation),
                    "previous_action": None,
                    "reward": 0.0,
                    "done": False,
                }],
                maxlen=history_length,
            )
            rollout_seed = seed + _SPLIT_OFFSETS[split] + world_index * 65_537 + 17
            rng = random.Random(rollout_seed)
            topology_metadata.append({
                "topology_id": topology_id,
                "width": spec.width,
                "height": spec.height,
                "obstacle_count": len(spec.static_obstacles),
                "moving_obstacle_period": spec.period,
            })

            for step_index in range(steps_per_world):
                action = rng.choice(ACTIONS)
                transition = world.step(state, action)
                example_id = _sha256(
                    f"{split}:{topology_id}:{world_index}:{step_index}".encode()
                )[:24]
                records.append({
                    "example_id": example_id,
                    "split": split,
                    "agent_input": {
                        "history": list(history),
                        "action": action,
                    },
                    "target_observation": _serialize_observation(transition.observation),
                })
                evaluator_labels.append({
                    "example_id": example_id,
                    "topology_id": topology_id,
                    "step_index": step_index,
                    "previous_state": _serialize_hidden_state(transition.previous),
                    "next_state": _serialize_hidden_state(transition.next_state),
                    "reward": transition.reward,
                    "done": transition.done,
                })
                history.append({
                    "observation": _serialize_observation(transition.observation),
                    "previous_action": action,
                    "reward": transition.reward,
                    "done": transition.done,
                })
                state = transition.next_state
                if transition.done:
                    break

        input_payload = _json_bytes(records)
        label_payload = _json_bytes(evaluator_labels)
        input_name = f"{split}.jsonl"
        label_name = f"{split}.labels.jsonl"
        (destination / input_name).write_bytes(input_payload)
        (destination / label_name).write_bytes(label_payload)
        split_manifest[split] = {
            "input_file": input_name,
            "input_count": len(records),
            "input_sha256": _sha256(input_payload),
            "evaluator_labels_file": label_name,
            "evaluator_labels_count": len(evaluator_labels),
            "evaluator_labels_sha256": _sha256(label_payload),
            "topologies": topology_metadata,
        }

    manifest: dict[str, Any] = {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "worlds_per_split": worlds_per_split,
        "steps_per_world": steps_per_world,
        "history_length": history_length,
        "observation_radius": observation_radius,
        "total_examples": sum(item["input_count"] for item in split_manifest.values()),
        "splits": split_manifest,
        "agent_input_contract": (
            "Only agent_input.history and agent_input.action may be passed to an agent. "
            "example_id, split, target_observation, evaluator label files, topology IDs, "
            "and hidden state are supervision or evaluator metadata, never agent inputs."
        ),
        "split_policy": (
            "Independent deterministic world generation. Train/dev/test use 6x6 maps and 3 "
            "static obstacles. ood_size uses 8x8 maps with 3 obstacles; ood_density "
            "uses 6x6 maps with 9 obstacles; ood_combined uses 8x8 maps with 9 "
            "obstacles. This separates size and density shifts. Topology hashes are "
            "disjoint across all splits."
        ),
    }
    manifest_payload = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    (destination / "manifest.json").write_bytes(manifest_payload)
    manifest["manifest_sha256"] = _sha256(manifest_payload)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds-per-split", type=int, default=8)
    parser.add_argument("--steps-per-world", type=int, default=64)
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--observation-radius", type=int, default=1)
    args = parser.parse_args()
    manifest = materialize_observation_dataset(
        args.output_dir,
        seed=args.seed,
        worlds_per_split=args.worlds_per_split,
        steps_per_world=args.steps_per_world,
        history_length=args.history_length,
        observation_radius=args.observation_radius,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
