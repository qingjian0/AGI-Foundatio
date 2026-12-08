"""Deterministic stress benchmarks for sequential change-point monitors.

The benchmark reports empirical behavior under named synthetic processes. It does
not turn configured thresholds into distribution-free guarantees.
"""
from __future__ import annotations

import random
import statistics
from dataclasses import asdict, dataclass
from collections.abc import Callable

from agi_ai.active_exploration import CUSUM, PageHinkley


@dataclass(frozen=True)
class Scenario:
    name: str
    change_point: int | None
    description: str


@dataclass(frozen=True)
class DetectorMetrics:
    scenario: str
    detector: str
    trials: int
    false_alarm_rate: float
    detection_rate: float | None
    median_detection_delay: float | None


SCENARIOS = (
    Scenario("stationary_iid", None, "N(0, 1) stationary independent noise"),
    Scenario("abrupt_mean_shift", 150, "mean shifts from 0 to 1 at the change point"),
    Scenario("gradual_mean_drift", 150, "mean ramps linearly from 0 to 1 after the change point"),
    Scenario("autocorrelated_null", None, "stationary AR(1) null with coefficient 0.8"),
    Scenario("heteroscedastic_null", None, "zero-mean noise whose standard deviation doubles"),
)


def _sample(rng: random.Random, scenario: str, index: int, length: int,
            previous: float) -> tuple[float, float]:
    if scenario == "stationary_iid":
        return rng.gauss(0.0, 1.0), previous
    if scenario == "abrupt_mean_shift":
        return rng.gauss(1.0 if index >= 150 else 0.0, 1.0), previous
    if scenario == "gradual_mean_drift":
        progress = min(1.0, max(0.0, (index - 150) / max(1, length - 150)))
        return rng.gauss(progress, 1.0), previous
    if scenario == "autocorrelated_null":
        current = 0.8 * previous + rng.gauss(0.0, 0.6)
        return current, current
    if scenario == "heteroscedastic_null":
        scale = 2.0 if index >= length // 2 else 1.0
        return rng.gauss(0.0, scale), previous
    raise ValueError(f"unknown scenario: {scenario}")


def _detectors() -> tuple[tuple[str, Callable[[], object]], ...]:
    return (
        ("cusum", lambda: CUSUM(target_mean=0.0, allowance=0.25, threshold=5.0)),
        ("page_hinkley", lambda: PageHinkley(delta=0.05, threshold=5.0)),
    )


def run_change_detection_benchmark(
    *, trials: int = 100, length: int = 300, seed: int = 20261208
) -> list[DetectorMetrics]:
    """Evaluate fixed detector settings on reproducible synthetic processes.

    False alarm is counted per trial if the first alarm precedes a known change
    point, or occurs anywhere in a no-change scenario. Detection delay is measured
    from the known change point to the first alarm. A missed change contributes
    to detection_rate but not to the conditional median delay.
    """
    if trials < 1:
        raise ValueError("trials must be positive")
    if length < 200:
        raise ValueError("length must be at least 200")

    reports: list[DetectorMetrics] = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        for detector_index, (detector_name, factory) in enumerate(_detectors()):
            false_alarms = 0
            detections = 0
            delays: list[int] = []
            for trial in range(trials):
                rng = random.Random(seed + scenario_index * 1_000_003
                                    + detector_index * 10_007 + trial)
                detector = factory()
                previous = 0.0
                first_alarm: int | None = None
                for index in range(length):
                    value, previous = _sample(rng, scenario.name, index, length, previous)
                    result = detector.update(value)
                    if result["alarm"] and first_alarm is None:
                        first_alarm = index
                cp = scenario.change_point
                if cp is None:
                    if first_alarm is not None:
                        false_alarms += 1
                else:
                    if first_alarm is not None and first_alarm < cp:
                        false_alarms += 1
                    elif first_alarm is not None:
                        detections += 1
                        delays.append(first_alarm - cp)
            reports.append(DetectorMetrics(
                scenario=scenario.name,
                detector=detector_name,
                trials=trials,
                false_alarm_rate=false_alarms / trials,
                detection_rate=(None if scenario.change_point is None
                                else detections / trials),
                median_detection_delay=(None if not delays
                                        else float(statistics.median(delays))),
            ))
    return reports


def benchmark_as_dicts(**kwargs: int) -> list[dict[str, object]]:
    """Return JSON-serializable metric dictionaries for CLI/report consumers."""
    return [asdict(item) for item in run_change_detection_benchmark(**kwargs)]
