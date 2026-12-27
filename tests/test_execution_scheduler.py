from __future__ import annotations

import pytest

from agi_ai.execution.scheduler import (
    AdaptiveScheduler,
    RetryPolicy,
    Task,
    TaskGraph,
    plan_git_batch,
    run_with_retry,
)


def test_graph_releases_tasks_only_after_dependencies() -> None:
    graph = TaskGraph([Task("a"), Task("b", ("a",)), Task("c", ("a",))])
    assert graph.ready(set()) == ["a"]
    assert graph.ready({"a"}) == ["b", "c"]


def test_graph_rejects_cycles_and_missing_dependencies() -> None:
    with pytest.raises(ValueError, match="cycle"):
        TaskGraph([Task("a", ("b",)), Task("b", ("a",))])
    with pytest.raises(ValueError, match="unknown dependencies"):
        TaskGraph([Task("a", ("missing",))])


def test_adaptive_scheduler_grows_and_reduces() -> None:
    scheduler = AdaptiveScheduler(initial=2, maximum=5, window_size=2)
    scheduler.observe(0.1, True)
    assert scheduler.observe(0.1, True) == 3
    assert scheduler.observe(0.1, False) == 1


def test_retry_policy_honors_retry_after_and_cap() -> None:
    policy = RetryPolicy(max_attempts=3, base_delay=0.5, max_delay=2)
    assert policy.delay(3) == 2
    assert policy.delay(1, retry_after=1.25) == 1.25
    assert policy.can_retry(2)
    assert not policy.can_retry(3)


def test_run_with_retry_retries_then_succeeds() -> None:
    attempts = 0
    delays = []

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise OSError("temporary")
        return "ok"

    assert run_with_retry(operation, RetryPolicy(), delays.append) == "ok"
    assert attempts == 3
    assert delays == [0.25, 0.5]


def test_git_batch_plan_orders_dependent_writes() -> None:
    plan = plan_git_batch(["z.py", "a.py", "a.py"], branch="feature/x", expected_head="abc")
    assert [item["stage"] for item in plan] == [
        "create_blobs", "create_tree", "create_commit", "update_ref"
    ]
    assert plan[0]["count"] == "2"
    assert plan[-1]["expected_head"] == "abc"
