"""Dependency-aware scheduler and adaptive concurrency primitives."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable


@dataclass(frozen=True)
class Task:
    task_id: str
    dependencies: tuple[str, ...] = ()


class TaskGraph:
    def __init__(self, tasks: Iterable[Task]) -> None:
        task_list = list(tasks)
        self.tasks = {task.task_id: task for task in task_list}
        if len(self.tasks) != len(task_list):
            raise ValueError("duplicate task id")
        for task in self.tasks.values():
            missing = set(task.dependencies) - self.tasks.keys()
            if missing:
                raise ValueError(f"{task.task_id} has unknown dependencies: {sorted(missing)}")
        self._assert_acyclic()

    def _assert_acyclic(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(task_id: str) -> None:
            if task_id in visiting:
                raise ValueError("task graph contains a cycle")
            if task_id in visited:
                return
            visiting.add(task_id)
            for dependency in self.tasks[task_id].dependencies:
                visit(dependency)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in self.tasks:
            visit(task_id)

    def ready(self, completed: set[str], running: set[str] | None = None) -> list[str]:
        running = running or set()
        return [
            task_id for task_id, task in self.tasks.items()
            if task_id not in completed and task_id not in running
            and set(task.dependencies) <= completed
        ]


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 0.25
    max_delay: float = 8.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("retry limits must be positive and delays non-negative")

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        if attempt < 1:
            raise ValueError("attempt is one-based")
        if retry_after is not None:
            return max(0.0, min(self.max_delay, retry_after))
        return min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))

    def can_retry(self, attempt: int) -> bool:
        return attempt < self.max_attempts


@dataclass
class AdaptiveScheduler:
    minimum: int = 1
    maximum: int = 16
    initial: int = 2
    window_size: int = 12
    latency_target: float = 1.0
    error_threshold: float = 0.10
    current: int = field(init=False)
    _samples: deque[tuple[float, bool]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.minimum < 1 or self.maximum < self.minimum:
            raise ValueError("invalid concurrency bounds")
        if not self.minimum <= self.initial <= self.maximum:
            raise ValueError("initial concurrency must be within bounds")
        if self.window_size < 1 or self.latency_target <= 0:
            raise ValueError("window_size and latency_target must be positive")
        if not 0 <= self.error_threshold <= 1:
            raise ValueError("error_threshold must be between 0 and 1")
        self.current = self.initial
        self._samples = deque(maxlen=self.window_size)

    def observe(self, latency: float, success: bool, *, retry_after: float | None = None) -> int:
        if latency < 0:
            raise ValueError("latency must be non-negative")
        self._samples.append((latency, success))
        if retry_after is not None or not success:
            self.current = max(self.minimum, self.current // 2)
        elif len(self._samples) == self.window_size:
            error_rate = sum(not ok for _, ok in self._samples) / len(self._samples)
            mean_latency = sum(value for value, _ in self._samples) / len(self._samples)
            if error_rate > self.error_threshold or mean_latency > self.latency_target:
                self.current = max(self.minimum, self.current // 2)
            elif error_rate == 0 and mean_latency <= self.latency_target * 0.7:
                self.current = min(self.maximum, self.current + 1)
        return self.current


def run_with_retry(operation: Callable[[], object], policy: RetryPolicy,
                   sleep: Callable[[float], None] = time.sleep) -> object:
    attempt = 1
    while True:
        try:
            return operation()
        except Exception:  # noqa: BLE001 - retry wrapper delegates final error to caller
            if not policy.can_retry(attempt):
                raise
            sleep(policy.delay(attempt))
            attempt += 1


def plan_git_batch(paths: Iterable[str], *, branch: str, expected_head: str) -> list[dict[str, str]]:
    """Return ordered Git Data API stages; actual API calls belong to the adapter."""
    normalized = sorted(set(paths))
    if not branch or not expected_head:
        raise ValueError("branch and expected_head are required")
    if not normalized or any(path.startswith("/") or ".." in path.split("/") for path in normalized):
        raise ValueError("paths must be non-empty repository-relative paths")
    return [
        {"stage": "create_blobs", "parallel": "true", "count": str(len(normalized))},
        {"stage": "create_tree", "parallel": "false", "count": "1"},
        {"stage": "create_commit", "parallel": "false", "count": "1"},
        {"stage": "update_ref", "parallel": "false", "count": "1",
         "branch": branch, "expected_head": expected_head},
    ]
