"""Matched sequential-query pilot for ANC persistent local traversal.

This benchmark compares ordinary four-probe IVF against a stateful cursor
that routes locally for correlated queries and globally re-anchors on
abrupt shifts. Synthetic vectors isolate routing mechanics from language
quality. No model capability claim is made.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from agi_ai.anc_evidence_ivf import ANCEvidenceIVFIndex
from agi_ai.anc_persistent_traversal import ANCPersistentTraversal, TraversalCursor


def _unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def run(
    seed: int,
    *,
    n: int = 100_000,
    streams: int = 4,
    steps: int = 32,
    abrupt_every: int = 0,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    prototypes = _unit(torch.randn(256, 32, generator=g))
    labels = torch.randint(256, (n,), generator=g)
    keys = _unit(
        prototypes[labels] + 0.5 * _unit(torch.randn(n, 32, generator=g)),
    )
    index = ANCEvidenceIVFIndex(
        keys, clusters=512, train_size=32_768, block_size=1_024,
        build_block=4_096, seed=seed,
    )
    router = ANCPersistentTraversal(
        index, degree=16, local_probe_count=1, global_probes=4,
        min_query_similarity=0.10, min_local_similarity=0.38,
        min_local_margin=0.01,
    )
    packed_keys = index.materialize_keys()
    valid = index.valid.tolist()

    rows: dict[str, dict[str, Any]] = {}
    for mode in ("global_ivf4", "persistent_local"):
        timings: list[float] = []
        scans: list[int] = []
        centers: list[int] = []
        target_hits = 0
        exact_agreement = 0
        reanchors = 0
        local_steps = 0
        for stream in range(streams):
            cursor: TraversalCursor | None = None
            current = rng.choice(valid)
            for step in range(steps):
                if abrupt_every and step > 0 and step % abrupt_every == 0:
                    current = rng.choice(valid)
                elif cursor is not None and mode == "persistent_local":
                    current = rng.choice(router.neighbors[cursor.cluster_id].tolist())
                elif cursor is not None:
                    current = rng.choice(router.neighbors[cursor.cluster_id].tolist())

                lo = int(index.offsets[current])
                hi = int(index.offsets[current + 1])
                note_pos = rng.randrange(lo, hi)
                target = int(index.ids[note_pos])
                noise = _unit(torch.randn(32, generator=g))
                query = _unit(keys[target] + 0.10 * noise)

                started = time.perf_counter()
                if mode == "global_ivf4":
                    result = index.search(query, top_k=1, nprobe=4)
                    center_count = index.occupied_clusters
                else:
                    result = router.search(query, cursor, top_k=1)
                    cursor = result.cursor
                    center_count = result.stats.center_evaluations
                    reanchors += int(result.stats.reanchored)
                    local_steps += int(result.stats.local)
                    result = result.search
                timings.append((time.perf_counter() - started) * 1e6)
                scans.append(result.stats.scanned)
                centers.append(center_count)
                predicted = int(result.indices[0])
                target_hits += int(predicted == target)

                # Exhaustive search over the same packed code vectors is the
                # retrieval oracle. It is kept outside the timed query path.
                ref = int((packed_keys @ query).argmax())
                exact_agreement += int(predicted == ref)

            # A new stream starts with no routing state.
            cursor = None

        rows[mode] = {
            "target_top1": target_hits / (streams * steps),
            "packed_full_scan_agreement": exact_agreement / (streams * steps),
            "mean_scanned_notes": statistics.fmean(scans),
            "mean_scan_fraction": statistics.fmean(scans) / n,
            "mean_centroid_evaluations": statistics.fmean(centers),
            "p50_us": statistics.median(timings),
            "p95_us": sorted(timings)[min(len(timings) - 1, int(0.95 * len(timings)))],
            "reanchors": reanchors,
            "local_steps": local_steps,
        }

    return {
        "seed": seed,
        "n": n,
        "streams": streams,
        "steps_per_stream": steps,
        "queries": streams * steps,
        "abrupt_every": abrupt_every,
        "index_bytes": index.resident_bytes,
        "fp32_key_bytes": n * 32 * 4,
        "compression_ratio": n * 32 * 4 / index.resident_bytes,
        "occupied_clusters": index.occupied_clusters,
        "modes": rows,
        "evidence_scope": "synthetic_clustered_sequential_routing_not_language_retrieval",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--abrupt-every", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be nonempty and unique")
    if min(args.n, args.streams, args.steps) < 1 or args.abrupt_every < 0:
        parser.error("n, streams and steps must be positive; abrupt-every nonnegative")
    results = [
        run(
            seed, n=args.n, streams=args.streams, steps=args.steps,
            abrupt_every=args.abrupt_every,
        )
        for seed in args.seeds
    ]
    summary = {
        "schema_version": "anc-persistent-local-traversal-v1",
        "runs": results,
        "evidence_scope": "synthetic_clustered_sequential_routing_not_language_retrieval",
    }
    rendered = json.dumps(summary, allow_nan=False, sort_keys=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
