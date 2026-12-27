"""Reproducible toy benchmark for UAGI-001/002.

Standard-library only. This is a narrow statistical diagnostic simulation,
not an AGI implementation or cognitive benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter

ALPHA = 0.95
BETA = 0.05
HYPOTHESES = {"H_E": (0.6, 1.0), "H_W": (1.0, 0.6)}
CATEGORIES = ((0, 0), (0, 1), (1, 0), (1, 1))


def joint_distribution(p: float, q: float, alpha: float = ALPHA,
                       beta: float = BETA) -> dict[tuple[int, int], float]:
    """Return P(Z=z,Y=y) under the stated conditional-independence model."""
    result = {}
    for z, y in CATEGORIES:
        total = 0.0
        for a in (0, 1):
            pa = p if a else 1.0 - p
            pz = (alpha if z else 1.0 - alpha) if a else (
                beta if z else 1.0 - beta
            )
            py = (q if y else 1.0 - q) if a else (1.0 if y == 0 else 0.0)
            total += pa * pz * py
        result[(z, y)] = total
    return result


def sample(p: float, q: float, rng: random.Random,
           alpha: float = ALPHA, beta: float = BETA) -> tuple[int, int]:
    a = int(rng.random() < p)
    y = int(a == 1 and rng.random() < q)
    z = int(rng.random() < (alpha if a else beta))
    return z, y


def kl_divergence(p: dict, q: dict) -> float:
    return sum(v * math.log(v / q[k]) for k, v in p.items() if v > 0)


def posterior_update(prior: list[float], likelihood: list[float]) -> list[float]:
    weighted = [a * b for a, b in zip(prior, likelihood, strict=True)]
    total = sum(weighted)
    if total <= 0:
        raise ValueError("all candidate likelihoods are zero")
    return [v / total for v in weighted]


def sequential_trial(truth: str, rng: random.Random, max_steps: int,
                     threshold: float) -> dict:
    prior = [0.5, 0.5]
    distributions = {
        name: joint_distribution(*params) for name, params in HYPOTHESES.items()
    }
    p, q = HYPOTHESES[truth]
    for step in range(1, max_steps + 1):
        z, y = sample(p, q, rng)
        prior = posterior_update(
            prior,
            [distributions["H_E"][(z, y)], distributions["H_W"][(z, y)]],
        )
        if max(prior) >= threshold:
            decision = "H_E" if prior[0] > prior[1] else "H_W"
            return {"decision": decision, "steps": step,
                    "confidence": max(prior), "correct": decision == truth}
    return {"decision": None, "steps": max_steps,
            "confidence": max(prior), "correct": False}


def unknown_family_trial(p: float, q: float, rng: random.Random,
                         max_steps: int, threshold: float) -> dict:
    """Compare fixed H_E/H_W with a Dirichlet-categorical H_bottom.

    H_bottom is an anomaly comparator, not a causal mechanism learner.
    """
    fixed = [joint_distribution(*HYPOTHESES["H_E"]),
             joint_distribution(*HYPOTHESES["H_W"])]
    weights = [1 / 3, 1 / 3, 1 / 3]
    counts = [1, 1, 1, 1]
    for step in range(1, max_steps + 1):
        obs = sample(p, q, rng)
        index = CATEGORIES.index(obs)
        predictive_unknown = counts[index] / sum(counts)
        weights = posterior_update(
            weights,
            [fixed[0][obs], fixed[1][obs], predictive_unknown],
        )
        counts[index] += 1
        if max(weights) >= threshold:
            label = ("H_E", "H_W", "H_bottom")[weights.index(max(weights))]
            return {"decision": label, "steps": step,
                    "confidence": max(weights)}
    return {"decision": None, "steps": max_steps,
            "confidence": max(weights)}


def run(seed: int = 20261208, trials: int = 10000,
        max_steps: int = 500, threshold: float = 0.95) -> dict:
    rng = random.Random(seed)
    dist_e = joint_distribution(*HYPOTHESES["H_E"])
    dist_w = joint_distribution(*HYPOTHESES["H_W"])
    y_success_e = sum(v for (z, y), v in dist_e.items() if y == 1)
    y_success_w = sum(v for (z, y), v in dist_w.items() if y == 1)

    in_family = []
    for _ in range(trials):
        truth = "H_E" if rng.random() < 0.5 else "H_W"
        in_family.append(sequential_trial(truth, rng, max_steps, threshold))

    out_family = [
        unknown_family_trial(0.8, 0.75, rng, max_steps, threshold)
        for _ in range(trials)
    ]
    counts = Counter(row["decision"] for row in out_family)
    return {
        "seed": seed,
        "trials_per_condition": trials,
        "max_steps": max_steps,
        "posterior_threshold": threshold,
        "P_Y_success_H_E": y_success_e,
        "P_Y_success_H_W": y_success_w,
        "KL_H_E_to_H_W": kl_divergence(dist_e, dist_w),
        "KL_H_W_to_H_E": kl_divergence(dist_w, dist_e),
        "in_family": {
            "decision_rate": sum(r["decision"] is not None for r in in_family) / trials,
            "accuracy_all": sum(r["correct"] for r in in_family) / trials,
            "mean_steps": sum(r["steps"] for r in in_family) / trials,
        },
        "out_of_family": {
            "decision_counts": dict(counts),
            "mean_steps": sum(r["steps"] for r in out_family) / trials,
            "warning": "H_bottom flags mismatch; it does not discover a causal explanation.",
        },
    }


def self_check() -> None:
    e = joint_distribution(*HYPOTHESES["H_E"])
    w = joint_distribution(*HYPOTHESES["H_W"])
    assert abs(sum(e.values()) - 1.0) < 1e-12
    assert abs(sum(w.values()) - 1.0) < 1e-12
    assert abs(sum(v for (z, y), v in e.items() if y) - 0.6) < 1e-12
    assert abs(sum(v for (z, y), v in w.items() if y) - 0.6) < 1e-12
    assert abs(e[(0, 0)] - 0.38) < 1e-12
    assert abs(w[(1, 0)] - 0.38) < 1e-12
    assert kl_divergence(e, w) > 1.0
    assert kl_divergence(e, w) == kl_divergence(w, e)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.check:
        print(json.dumps({"self_check": "passed"}, indent=2))
        return
    print(json.dumps(run(args.seed, args.trials, args.max_steps, args.threshold),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
