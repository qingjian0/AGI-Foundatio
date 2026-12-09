from __future__ import annotations

from scripts.evaluate_observation_dataset import evaluate_observation_dataset
from scripts.materialize_observation_dataset import materialize_observation_dataset


def test_lookup_evaluator_trains_only_on_train_and_reports_held_out_splits(tmp_path) -> None:
    data_dir = tmp_path / "data"
    manifest = materialize_observation_dataset(
        data_dir,
        seed=41,
        worlds_per_split=2,
        steps_per_world=6,
    )

    report = evaluate_observation_dataset(data_dir)

    assert report["training_examples"] == manifest["splits"]["train"]["input_count"]
    assert report["reactive_training_transitions"] > 0
    assert report["history_training_transitions"] > 0
    assert set(report["splits"]) == {"train", "dev", "test", "ood_size", "ood_density", "ood_combined"}
    assert report["splits"]["train"]["reactive_observation_lookup"]["coverage"] == 1.0
    assert report["splits"]["train"]["finite_history_lookup"]["coverage"] == 1.0
    for split in ("dev", "test", "ood_size", "ood_density", "ood_combined"):
        for model in ("reactive_observation_lookup", "finite_history_lookup"):
            metrics = report["splits"][split][model]
            assert metrics["examples"] > 0
            assert 0.0 <= metrics["coverage"] <= 1.0
            assert 0.0 <= metrics["overall_accuracy"] <= 1.0
            assert 0.0 <= metrics["accuracy_on_covered"] <= 1.0


def test_lookup_evaluator_is_deterministic(tmp_path) -> None:
    data_dir = tmp_path / "data"
    materialize_observation_dataset(
        data_dir,
        seed=53,
        worlds_per_split=1,
        steps_per_world=4,
    )

    first = evaluate_observation_dataset(data_dir)
    second = evaluate_observation_dataset(data_dir)

    assert first == second
