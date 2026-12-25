from __future__ import annotations

from agi_ai.benchmark import build_suite
from scripts.aggregate_g3_200 import dominates
from scripts.run_g3_candidate import TASKS


def test_g3_suite_has_five_balanced_task_families() -> None:
    train, ood = build_suite(seed=17, examples_per_task=3)
    assert len(train) == len(ood) == 15
    assert {item.task for item in train} == set(TASKS)
    assert {item.task for item in ood} == set(TASKS)
    assert all(sum(item.task == task for item in train) == 3 for task in TASKS)
    assert all(sum(item.task == task for item in ood) == 3 for task in TASKS)


def test_g3_runner_emits_per_task_metrics_for_all_families() -> None:
    from scripts.generate_architecture_candidates import generate_candidates
    from scripts.run_g3_candidate import run_candidate

    candidate_id = generate_candidates()[0]["candidate_id"]
    report = run_candidate(
        candidate_id=candidate_id,
        catalog="v1",
        seed=17,
        steps=1,
        batch_size=2,
        examples_per_task=1,
        max_new_bytes=8,
    )
    assert report["schema_version"] == "g3-five-task-v1"
    assert set(report["ood"]["per_task"]) == set(TASKS)
    assert report["protocol"]["train_examples"] == 5
    assert report["protocol"]["ood_examples"] == 5
    assert len(report["protocol"]["dataset_sha256"]) == 64


def test_g3_pareto_dominance_uses_accuracy_and_resource_axes() -> None:
    better = {
        "macro_ood_em": 0.8,
        "worst_task_ood_em": 0.6,
        "ood_latency_ms": 4.0,
        "parameters": 120000.0,
        "peak_memory_mb": 300.0,
    }
    worse = {
        "macro_ood_em": 0.7,
        "worst_task_ood_em": 0.5,
        "ood_latency_ms": 5.0,
        "parameters": 130000.0,
        "peak_memory_mb": 350.0,
    }
    assert dominates(better, worse)
    assert not dominates(worse, better)
