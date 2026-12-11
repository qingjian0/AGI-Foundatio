"""Counterexample minimization and evidence-gated mechanism revision.

These utilities are deterministic when caller-supplied inputs are deterministic.
They provide local minimality and held-out regression accounting, not proofs of
global optimality.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")
Label = TypeVar("Label")


@dataclass(frozen=True)
class ShrinkResult(Generic[T]):
    """Result of bounded greedy shrinking under a caller-defined relation."""

    original: T
    reduced: T
    evaluations: int
    is_1_minimal: bool
    budget_exhausted: bool


def shrink_counterexample(
    failing_case: T,
    shrink: Callable[[T], Iterable[T]],
    is_failure: Callable[[T], bool],
    *,
    max_evaluations: int = 1_000,
) -> ShrinkResult[T]:
    """Greedily reduce a failing input while preserving its failure predicate.

    The shrink function defines allowed simplifications and their order.
    At termination, is_1_minimal means every immediate shrink candidate of the
    returned input was checked and none preserved failure. This is local
    minimality, not a globally smallest counterexample.
    """
    if max_evaluations < 1:
        raise ValueError("max_evaluations must be positive")
    if not is_failure(failing_case):
        raise ValueError("the initial case must satisfy the failure predicate")

    current = failing_case
    evaluations = 0
    seen: list[T] = [failing_case]
    while True:
        reduced = False
        for candidate in shrink(current):
            if any(candidate == previous for previous in seen):
                continue
            if evaluations >= max_evaluations:
                return ShrinkResult(failing_case, current, evaluations, False, True)
            seen.append(candidate)
            evaluations += 1
            if is_failure(candidate):
                current = candidate
                reduced = True
                break
        if reduced:
            continue
        return ShrinkResult(failing_case, current, evaluations, True, False)


@dataclass(frozen=True)
class RevisionReport:
    """Held-out comparison of a proposed mechanism against its baseline."""

    case_count: int
    baseline_accuracy: float
    candidate_accuracy: float
    accuracy_delta: float
    baseline_errors: int
    candidate_errors: int
    fixed_indices: tuple[int, ...]
    regression_indices: tuple[int, ...]
    accepted: bool


def evaluate_mechanism_revision(
    cases: Sequence[T],
    oracle: Callable[[T], Label],
    baseline_predict: Callable[[T], Label],
    candidate_predict: Callable[[T], Label],
    *,
    minimum_improvement: float = 0.0,
    max_regressions: int = 0,
) -> RevisionReport:
    """Gate a revision on held-out accuracy and an explicit regression budget.

    Each case is evaluated once by the oracle and both predictors. The caller
    must provide genuinely held-out cases; this function cannot detect leakage
    or an incorrect oracle.
    """
    if not cases:
        raise ValueError("at least one held-out case is required")
    if not 0.0 <= minimum_improvement <= 1.0:
        raise ValueError("minimum_improvement must be in [0, 1]")
    if max_regressions < 0:
        raise ValueError("max_regressions must be non-negative")

    fixed: list[int] = []
    regressions: list[int] = []
    baseline_errors = 0
    candidate_errors = 0
    for index, case in enumerate(cases):
        expected = oracle(case)
        baseline = baseline_predict(case)
        candidate = candidate_predict(case)
        baseline_wrong = baseline != expected
        candidate_wrong = candidate != expected
        baseline_errors += int(baseline_wrong)
        candidate_errors += int(candidate_wrong)
        if baseline_wrong and not candidate_wrong:
            fixed.append(index)
        elif candidate_wrong and not baseline_wrong:
            regressions.append(index)

    count = len(cases)
    baseline_accuracy = (count - baseline_errors) / count
    candidate_accuracy = (count - candidate_errors) / count
    delta = candidate_accuracy - baseline_accuracy
    accepted = len(regressions) <= max_regressions and delta >= minimum_improvement
    return RevisionReport(
        case_count=count,
        baseline_accuracy=baseline_accuracy,
        candidate_accuracy=candidate_accuracy,
        accuracy_delta=delta,
        baseline_errors=baseline_errors,
        candidate_errors=candidate_errors,
        fixed_indices=tuple(fixed),
        regression_indices=tuple(regressions),
        accepted=accepted,
    )
