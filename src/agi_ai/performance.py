"""Small, dependency-free concurrency benchmark utilities.

The harness measures local thread-pool workloads. It does not measure remote
GitHub connector latency, GitHub API quotas, or hosted Actions capacity.
"""
from __future__ import annotations

import hashlib
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any


def percentile(values: list[float], quantile: float) -> float:
    """Return a nearest-rank percentile for a non-empty sample."""
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def _work(workload: str, io_delay: float, cpu_rounds: int, index: int) -> int:
    if workload == "io":
        time.sleep(io_delay)
        return index
    if workload == "cpu":
        payload = str(index).encode("ascii")
        digest = payload
        for _ in range(cpu_rounds):
            digest = hashlib.sha256(digest).digest()
        return digest[0]
    raise ValueError(f"unsupported workload: {workload}")


def benchmark_once(
    *,
    workload: str,
    task_count: int,
    workers: int,
    io_delay: float = 0.005,
    cpu_rounds: int = 1000,
) -> dict[str, Any]:
    """Run one batch and report wall time plus end-to-end task latency."""
    if task_count < 1 or workers < 1:
        raise ValueError("task_count and workers must be positive")
    if io_delay < 0 or cpu_rounds < 1:
        raise ValueError("io_delay must be non-negative and cpu_rounds positive")

    started = time.perf_counter()
    latencies: list[float] = []
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        submitted = {
            executor.submit(_work, workload, io_delay, cpu_rounds, index): time.perf_counter()
            for index in range(task_count)
        }
        for future in as_completed(submitted):
            try:
                future.result()
            except Exception:
                failures += 1
            latencies.append(time.perf_counter() - submitted[future])

    wall_seconds = time.perf_counter() - started
    completed = task_count - failures
    return {
        "workload": workload,
        "workers": workers,
        "tasks": task_count,
        "completed": completed,
        "failures": failures,
        "success_rate": completed / task_count,
        "wall_seconds": wall_seconds,
        "throughput_tasks_per_second": completed / wall_seconds if wall_seconds else 0.0,
        "latency_p50_seconds": percentile(latencies, 0.50),
        "latency_p95_seconds": percentile(latencies, 0.95),
    }


def benchmark_sweep(
    *,
    workload: str = "io",
    task_count: int = 40,
    worker_counts: list[int] | None = None,
    repeats: int = 5,
    warmups: int = 1,
    io_delay: float = 0.005,
    cpu_rounds: int = 1000,
) -> dict[str, Any]:
    """Run a repeatable worker-count sweep and compare against one worker."""
    counts = worker_counts or [1, 2, 4, 8]
    if not counts or any(count < 1 for count in counts) or len(set(counts)) != len(counts):
        raise ValueError("worker_counts must be non-empty, positive, and unique")
    if repeats < 1 or warmups < 0:
        raise ValueError("repeats must be positive and warmups non-negative")

    rows: list[dict[str, Any]] = []
    for workers in counts:
        for _ in range(warmups):
            benchmark_once(
                workload=workload, task_count=task_count, workers=workers,
                io_delay=io_delay, cpu_rounds=cpu_rounds,
            )
        samples = [
            benchmark_once(
                workload=workload, task_count=task_count, workers=workers,
                io_delay=io_delay, cpu_rounds=cpu_rounds,
            )
            for _ in range(repeats)
        ]
        wall_median = statistics.median(sample["wall_seconds"] for sample in samples)
        latencies = [
            sample["latency_p95_seconds"] for sample in samples
        ]
        completed = min(sample["completed"] for sample in samples)
        rows.append({
            "workers": workers,
            "repeats": repeats,
            "wall_seconds_median": wall_median,
            "throughput_tasks_per_second_median": statistics.median(
                sample["throughput_tasks_per_second"] for sample in samples
            ),
            "latency_p95_seconds_median": statistics.median(latencies),
            "success_rate_min": min(sample["success_rate"] for sample in samples),
            "completed_min": completed,
        })

    baseline = next((row for row in rows if row["workers"] == 1), None)
    if baseline is None:
        baseline = min(rows, key=lambda row: row["workers"])
    for row in rows:
        row["speedup_vs_one_worker"] = (
            baseline["wall_seconds_median"] / row["wall_seconds_median"]
            if row["wall_seconds_median"] else 0.0
        )

    return {
        "schema_version": 1,
        "workload": workload,
        "task_count": task_count,
        "worker_counts": counts,
        "warmups": warmups,
        "repeats": repeats,
        "baseline_workers": baseline["workers"],
        "results": rows,
        "interpretation": (
            "Thread-pool I/O results are workload-specific. CPU-bound Python threads "
            "are constrained by the GIL; use process-based or native parallelism "
            "benchmarks before selecting a CPU worker count."
        ),
    }
