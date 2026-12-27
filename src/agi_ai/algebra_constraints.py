"""Finite-domain equality propagation and replayable algebra certificates.

No arithmetic oracle, no assumption that symbols are standard integers.
Given two commutative associative binary operations with multiplication
distributing over addition, derive only equalities whose premises are
known. Partial closure may remain incomplete; inconsistency is rejected.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain, product

Key = tuple[str, int, int]


@dataclass(frozen=True)
class AlgebraStep:
    rule: str
    operator: str
    operands: tuple[int, ...]
    target: Key
    witness: Key
    value: int


def _validate(n: int, table: Mapping[Key, int]) -> dict[Key, int]:
    if type(n) is not int or n < 2:
        raise ValueError("domain size must be an integer >= 2")
    result = dict(table)
    for k, v in result.items():
        if (not isinstance(k, tuple) or len(k) != 3 or k[0] not in ("+", "*")
                or any(type(x) is not int or not 0 <= x < n for x in k[1:])
                or type(v) is not int or not 0 <= v < n):
            raise ValueError("invalid finite-algebra observation")
    return result


def _sides(table: Mapping[Key, int], n: int, rule: str, op: str,
           operands: tuple[int, ...]) -> tuple[Key, Key] | None:
    """Ground both sides of an equational axiom using only known inner operations."""
    if op not in ("+", "*") or any(type(x) is not int or not 0 <= x < n for x in operands):
        raise ValueError("invalid rule operands")
    if rule == "comm" and len(operands) == 2:
        a, b = operands
        return (op, a, b), (op, b, a)
    if rule == "assoc" and len(operands) == 3:
        a, b, c = operands
        ab, bc = table.get((op, a, b)), table.get((op, b, c))
        if ab is None or bc is None:
            return None
        return (op, ab, c), (op, a, bc)
    if rule == "distrib" and op == "*" and len(operands) == 3:
        a, b, c = operands
        bc = table.get(("+", b, c))
        ab, ac = table.get(("*", a, b)), table.get(("*", a, c))
        if bc is None or ab is None or ac is None:
            return None
        return ("*", a, bc), ("+", ab, ac)
    raise ValueError("unsupported algebra rule")


def derive_finite_algebra(n: int, observed: Mapping[Key, int]) -> tuple[dict[Key, int], list[AlgebraStep]]:
    """Apply deterministic equality propagation; return partial table and certificate."""
    table = _validate(n, observed)
    proof: list[AlgebraStep] = []

    def apply(rule: str, op: str, args: tuple[int, ...]) -> None:
        sides = _sides(table, n, rule, op, args)
        if sides is None:
            return
        left, right = sides
        a, b = table.get(left), table.get(right)
        if a is not None and b is not None:
            if a != b:
                raise ValueError("inconsistent algebra observations or derived values")
            return
        if a is not None:
            target, witness, value = right, left, a
        elif b is not None:
            target, witness, value = left, right, b
        else:
            return
        table[target] = value
        proof.append(AlgebraStep(rule, op, args, target, witness, value))

    while True:
        previous = len(table)
        for op in ("+", "*"):
            for operands in product(range(n), repeat=2):
                apply("comm", op, operands)
            for operands in product(range(n), repeat=3):
                apply("assoc", op, operands)
        for operands in product(range(n), repeat=3):
            apply("distrib", "*", operands)
        if len(table) == previous:
            return table, proof


def verify_algebra_certificate(
    n: int, observed: Mapping[Key, int], certificate: list[AlgebraStep],
) -> dict[Key, int]:
    """Replay each step; reject unknown premises, forged values, and overwrites.

    Verification proves each derived equality from supplied observations and the
    declared axioms. It does not establish that those observations describe nature.
    """
    table = _validate(n, observed)
    for step in certificate:
        if not isinstance(step, AlgebraStep):
            raise TypeError("invalid certificate step")
        sides = _sides(table, n, step.rule, step.operator, step.operands)
        if sides is None or (step.target, step.witness) not in (sides, sides[::-1]):
            raise ValueError("certificate rule premises or conclusion invalid")
        if step.target in table or step.witness not in table:
            raise ValueError("certificate overwrites known value or lacks witness")
        if type(step.value) is not int or step.value != table[step.witness]:
            raise ValueError("certificate value disagrees with witness")
        table[step.target] = step.value
    # A certificate can be valid step-by-step yet rest on contradictory
    # observations. Reject every already-grounded inconsistent equation,
    # without inventing values for still-unknown premises.
    rules = chain(
        ((rule, op, args)
         for op in ("+", "*")
         for rule, arity in (("comm", 2), ("assoc", 3))
         for args in product(range(n), repeat=arity)),
        (("distrib", "*", args) for args in product(range(n), repeat=3)),
    )
    for rule, op, args in rules:
        sides = _sides(table, n, rule, op, args)
        if (sides is not None and all(key in table for key in sides)
                and table[sides[0]] != table[sides[1]]):
            raise ValueError("certificate contains an inconsistent grounded equation")
    return table


def differentiable_algebra_losses(prob):
    """Commutativity, associativity, distributivity and entropy on a soft table.

    Input [2,N,N,N] probabilities, where first axis labels addition/multiplication.
    Same implementation as the finite arithmetic experiment. A caller may clamp
    observed cells to one-hot labels, never unknown targets. Uniform probabilities
    can satisfy soft identities; this regularizer alone is not a proof of correctness.
    """
    import torch
    if prob.ndim != 4 or prob.size(0) != 2 or len(set(prob.shape[1:])) != 1 or prob.size(1) < 2:
        raise ValueError("expected [2,N,N,N] operation distributions")
    add, mul = prob[0], prob[1]

    def sqdist(a, b):
        return (a-b).square().sum(-1).mean()

    comm = sqdist(add, add.transpose(0, 1)) + sqdist(mul, mul.transpose(0, 1))

    def assoc(t):
        left = torch.einsum("abk,kcd->abcd", t, t)
        right = torch.einsum("bck,akd->abcd", t, t)
        return sqdist(left, right)

    associativity = assoc(add) + assoc(mul)
    left = torch.einsum("bck,akd->abcd", add, mul)
    right = torch.einsum("abi,acj,ijd->abcd", mul, mul, add)
    distribution = sqdist(left, right)
    entropy = -(prob * prob.clamp_min(1e-9).log()).sum(-1).mean()
    return comm, associativity, distribution, entropy
