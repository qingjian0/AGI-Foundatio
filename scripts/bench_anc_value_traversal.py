"""Benchmark persistent ANC IVF traversal on controlled query streams.

This benchmark measures routing mechanics on synthetic clustered addresses.
It is not a real-text retrieval or language-capability evaluation.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from agi_ai.anc_evidence_ivf import ANCEvidenceIVFIndex
from agi_ai.anc_value_traversal import ANCValueIndexedTraversal


def unit(value: torch.Tensor) -> torch.Tensor:
    return F.normalize(value, dim=-1)


def make_stream(
    prototypes: torch.Tensor,
    *,
    seed: int,
    queries: int,
    overlap_rate: float,
    abrupt_shift: bool,
    noise: float = 0.10,
) -> list[tuple[torch.Tensor, int]]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    topic_count = int(prototypes.shape[0])
    first_topic = int(torch.randint(topic_count, (1,), generator=rng))
    second_topic = (first_topic + max(1, topic_count // 2)) % topic_count
    topic = first_topic
    previous: torch.Tensor | None = None
    stream: list[tuple[torch.Tensor, int]] = []
    for position in range(queries):
        if abrupt_shift and position == queries // 2:
            topic = second_topic
            previous = None
        fresh = unit(prototypes[topic] + noise * torch.randn(
            prototypes.shape[1], generator=rng,
        ))
        reuse = previous is not None and float(torch.rand((), generator=rng)) < overlap_rate
        if reuse:
            query = unit(previous + 0.025 * torch.randn(
                prototypes.shape[1], generator=rng,
            ))
        else:
            query = fresh
        stream.append((query, topic))
        previous = query
    return stream


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def run_case(
    *,
    seed: int,
    n: int,
    clusters: int,
    queries: int,
    overlap_rate: float,
    abrupt_shift: bool,
    dimension: int = 32,
) -> dict[str, Any]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    prototypes = unit(torch.randn(16, dimension, generator=rng))
    labels = torch.randint(16, (n,), generator=rng)
    keys = unit(prototypes[labels] + 0.25 * torch.randn(n, dimension, generator=rng))
    build_started = time.perf_counter()
    index = ANCEvidenceIVFIndex(
        keys,
        clusters=clusters,
        train_size=min(8192, n),
        block_size=512,
        build_block=2048,
        seed=seed,
    )
    build_seconds = time.perf_counter() - build_started
    traversal = ANCValueIndexedTraversal(
        index,
        neighbor_count=min(12, max(1, clusters - 1)),
        local_cluster_count=min(3, clusters),
        drift_threshold=0.35,
        max_local_hops=8,
        utility_weight=0.10,
    )
    stream = make_stream(
        prototypes,
        seed=seed + 100_000,
        queries=queries,
        overlap_rate=overlap_rate,
        abrupt_shift=abrupt_shift,
    )

    global_latencies: list[float] = []
    local_latencies: list[float] = []
    global_scanned: list[int] = []
    traversal_scanned: list[int] = []
    routes: dict[str, int] = {}
    agreements = 0
    global_hits = 0
    traversal_hits = 0
    local_feedback = 0
    cursor = None

    for query, gold_topic in stream:
        start = time.perf_counter()
        global_result = index.search(query, top_k=1, nprobe=4)
        global_latencies.append((time.perf_counter() - start) * 1e6)
        global_scanned.append(global_result.stats.scanned)

        start = time.perf_counter()
        traversal_result = traversal.search(
            query,
            cursor=cursor,
            top_k=1,
            global_nprobe=4,
        )
        local_latencies.append((time.perf_counter() - start) * 1e6)
        traversal_scanned.append(traversal_result.search.stats.scanned)
        routes[traversal_result.route] = routes.get(traversal_result.route, 0) + 1

        global_id = int(global_result.indices[0])
        traversal_id = int(traversal_result.search.indices[0])
        agreements += int(global_id == traversal_id)
        global_hit = int(labels[global_id]) == gold_topic
        traversal_hit = int(labels[traversal_id]) == gold_topic
        global_hits += int(global_hit)
        traversal_hits += int(traversal_hit)
        traversal.observe_feedback(traversal_result, float(traversal_hit))
        local_feedback += int(traversal_result.transition_edge is not None)
        cursor = traversal_result.cursor

    return {
        "seed": seed,
        "n": n,
        "clusters": clusters,
        "queries": queries,
        "overlap_rate": overlap_rate,
        "abrupt_shift": abrupt_shift,
        "build_seconds": build_seconds,
        "global_nprobe": 4,
        "global": {
            "target_topic_hit_rate": global_hits / queries,
            "p50_us": statistics.median(global_latencies),
            "p95_us": _p95(global_latencies),
            "mean_scanned": statistics.fmean(global_scanned),
            "scan_fraction": statistics.fmean(global_scanned) / n,
        },
        "persistent_traversal": {
            "target_topic_hit_rate": traversal_hits / queries,
            "global_top1_agreement": agreements / queries,
            "p50_us": statistics.median(local_latencies),
            "p95_us": _p95(local_latencies),
            "mean_scanned": statistics.fmean(traversal_scanned),
            "scan_fraction": statistics.fmean(traversal_scanned) / n,
            "global_reanchors": sum(value for key, value in routes.items() if key != "local"),
            "routes": routes,
            "feedback_transitions": local_feedback,
            "cursor_and_graph_bytes": traversal.resident_bytes,
        },
        "index_bytes": index.resident_bytes,
        "fp32_key_bytes": n * dimension * 4,
        "evidence_scope": "synthetic_clustered_query_streams_not_real_text",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--n", type=int, default=20_000)
    parser.add_argument("--clusters", type=int, default=64)
    parser.add_argument("--queries", type=int, default=96)
    parser.add_argument("--overlap-rates", nargs="+", type=float, default=[0.01, 0.10, 0.50, 0.90])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        not args.seeds or len(set(args.seeds)) != len(args.seeds)
        or args.n < 32 or args.clusters < 2 or args.queries < 4
        or any(not 0 <= rate <= 1 for rate in args.overlap_rates)
    ):
        parser.error("require unique seeds, n>=32, clusters>=2, queries>=4, and overlap rates in [0,1]")

    torch.set_num_threads(1)
    results = [
        run_case(
            seed=seed,
            n=args.n,
            clusters=args.clusters,
            queries=args.queries,
            overlap_rate=overlap,
            abrupt_shift=shift,
        )
        for seed in args.seeds
        for overlap in args.overlap_rates
        for shift in (False, True)
    ]

    def average(path: tuple[str, ...]) -> float:
        values = []
        for result in results:
            value: Any = result
            for key in path:
                value = value[key]
            values.append(float(value))
        return statistics.fmean(values)

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = usage / (1024 * 1024 if sys.platform == "darwin" else 1024)
    report = {
        "schema_version": "anc-value-indexed-persistent-traversal-v1",
        "protocol": {
            "seeds": args.seeds,
            "n": args.n,
            "clusters": args.clusters,
            "queries_per_stream": args.queries,
            "overlap_rates": args.overlap_rates,
            "abrupt_shift": "topic switches halfway through the stream; query cache is reset",
            "global_baseline": "packed IVF fixed nprobe=4",
            "local_candidate": "persistent centroid cursor + bounded local neighborhood + drift/hop re-anchor",
            "feedback": "post-retrieval binary topic-hit reward updates directed transition EMA",
        },
        "runs": results,
        "aggregate": {
            "global_target_topic_hit_rate": average(("global", "target_topic_hit_rate")),
            "traversal_target_topic_hit_rate": average(("persistent_traversal", "target_topic_hit_rate")),
            "global_top1_agreement": average(("persistent_traversal", "global_top1_agreement")),
            "global_p50_us": average(("global", "p50_us")),
            "traversal_p50_us": average(("persistent_traversal", "p50_us")),
            "global_p95_us": average(("global", "p95_us")),
            "traversal_p95_us": average(("persistent_traversal", "p95_us")),
            "global_scan_fraction": average(("global", "scan_fraction")),
            "traversal_scan_fraction": average(("persistent_traversal", "scan_fraction")),
            "traversal_reanchor_rate": average(("persistent_traversal", "global_reanchors")) / args.queries,
        },
        "process_peak_rss_mb": peak_rss_mb,
        "evidence_scope": "synthetic_controlled_index_routing_not_semantic_retrieval_or_AGI",
    }
    rendered = json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
