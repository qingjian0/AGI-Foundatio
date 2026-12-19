"""Cluster-level uncertainty estimates for shared-map retrieval."""
from __future__ import annotations

import random


def cluster_bootstrap_mean_ci(
    cluster_scores: list[float],
    seed: int = 0,
    replicates: int = 2_000,
) -> dict[str, float | int]:
    """Percentile CI by resampling whole independent maps, never individual queries."""
    if not cluster_scores:
        raise ValueError("at least one independent cluster is required")
    if replicates < 100:
        raise ValueError("replicates must be at least 100")
    rng = random.Random(seed)
    count = len(cluster_scores)
    means = sorted(
        sum(cluster_scores[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(replicates)
    )

    def percentile(q: float) -> float:
        position = (len(means) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(means) - 1)
        weight = position - lower
        return means[lower] * (1 - weight) + means[upper] * weight

    return {
        "clusters": count,
        "mean": sum(cluster_scores) / count,
        "ci95_low": percentile(0.025),
        "ci95_high": percentile(0.975),
        "bootstrap_replicates": replicates,
    }
