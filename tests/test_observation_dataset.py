from __future__ import annotations

import json

from scripts.materialize_observation_dataset import materialize_observation_dataset


def test_observation_dataset_is_deterministic_and_topology_disjoint(tmp_path) -> None:
    first = materialize_observation_dataset(
        tmp_path / "first",
        seed=29,
        worlds_per_split=2,
        steps_per_world=5,
    )
    second = materialize_observation_dataset(
        tmp_path / "second",
        seed=29,
        worlds_per_split=2,
        steps_per_world=5,
    )

    assert first == second
    topology_sets = [
        {item["topology_id"] for item in first["splits"][split]["topologies"]}
        for split in ("train", "dev", "test", "ood_size", "ood_density", "ood_combined")
    ]
    for index, left in enumerate(topology_sets):
        for right in topology_sets[index + 1 :]:
            assert left.isdisjoint(right)
    assert all(
        item["width"] == 8 and item["height"] == 8 and item["obstacle_count"] == 5
        for item in first["splits"]["ood_size"]["topologies"]
    )
    assert all(
        item["width"] == 6 and item["height"] == 6 and item["obstacle_count"] == 9
        for item in first["splits"]["ood_density"]["topologies"]
    )
    assert all(
        item["width"] == 8 and item["height"] == 8 and item["obstacle_count"] == 16
        for item in first["splits"]["ood_combined"]["topologies"]
    )
    assert all(
        item["width"] == 6 and item["height"] == 6
        for split in ("train", "dev", "test")
        for item in first["splits"][split]["topologies"]
    )


def test_agent_inputs_exclude_hidden_state_and_topology_metadata(tmp_path) -> None:
    manifest = materialize_observation_dataset(
        tmp_path,
        seed=7,
        worlds_per_split=1,
        steps_per_world=3,
    )
    input_path = tmp_path / manifest["splits"]["train"]["input_file"]
    labels_path = tmp_path / manifest["splits"]["train"]["evaluator_labels_file"]
    records = [json.loads(line) for line in input_path.read_text().splitlines()]
    labels = [json.loads(line) for line in labels_path.read_text().splitlines()]

    assert records and labels
    assert len(records) == len(labels)
    for record in records:
        agent_input = json.dumps(record["agent_input"], sort_keys=True)
        assert "phase" not in agent_input
        assert "world_id" not in agent_input
        assert "topology_id" not in agent_input
        assert "WorldState" not in agent_input
    assert "phase" in json.dumps(labels[0]["previous_state"])
    assert "topology_id" in labels[0]
    assert records[0]["example_id"] == labels[0]["example_id"]


def test_target_observation_matches_evaluator_next_state_position(tmp_path) -> None:
    manifest = materialize_observation_dataset(
        tmp_path,
        seed=11,
        worlds_per_split=1,
        steps_per_world=4,
    )
    split = manifest["splits"]["dev"]
    records = [
        json.loads(line)
        for line in (tmp_path / split["input_file"]).read_text().splitlines()
    ]
    labels = {
        item["example_id"]: item
        for item in (
            json.loads(line)
            for line in (tmp_path / split["evaluator_labels_file"]).read_text().splitlines()
        )
    }
    for record in records:
        label = labels[record["example_id"]]
        assert record["target_observation"]["position"] == [
            label["next_state"]["x"],
            label["next_state"]["y"],
        ]


def test_invalid_dataset_dimensions_are_rejected(tmp_path) -> None:
    import pytest

    with pytest.raises(ValueError, match="positive"):
        materialize_observation_dataset(tmp_path, worlds_per_split=0)
