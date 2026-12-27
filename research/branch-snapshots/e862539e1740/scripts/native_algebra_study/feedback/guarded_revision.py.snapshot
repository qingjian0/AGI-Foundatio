"""Public-only conservative revision acceptance. No hidden scorer or truth op input required."""
from __future__ import annotations
from typing import Callable, Iterable, TypeVar
T=TypeVar("T")


def accept_if_public_improves(initial: T, proposed: T, public_cases: Iterable,
                              passes: Callable[[T, object], bool]) -> tuple[T, bool]:
    """Reject changes to public-consistent initial answers; accept only a consistent fix.

    Soundness condition: for the task at hand, every true answer passes the public
    checks. Under that condition a truly correct initial answer is never replaced.
    Does not guarantee that a passing candidate is correct on hidden inputs.
    """
    cases=tuple(public_cases)
    if not cases or all(passes(initial,c) for c in cases):return initial,False
    if all(passes(proposed,c) for c in cases):return proposed,True
    return initial,False
