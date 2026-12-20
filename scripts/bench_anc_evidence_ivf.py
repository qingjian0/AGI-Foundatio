"""Three-seed scaling study for packed ANC evidence IVF.

Synthetic clustered addresses isolate index mechanics from language quality.
The study compares fixed nprobe and certified adaptive probing with an
exhaustive scan over exactly the same packed INT4 codes.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from agi_ai.anc_evidence_ivf import ANCEvidenceIVFIndex


def _unit(value: torch.Tensor) -> torch.Tensor:
    return F.normalize(value, dim=-1)


def run(seed: int, n: int, queries: int, dimension: int = 32) -> dict[str, Any]:
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    prototypes = _unit(torch.randn(256, dimension, generator=generator))
    labels = torch.randint(256, (n,), generator=generator)
    key_noise = _unit(torch.randn(n, dimension, generator=generator))
    keys = _unit(prototypes[labels] + 0.5 * key_noise)
    truth = torch.randperm(n, generator=generator)[:queries]
    query_noise = _unit(torch.randn(queries, dimension, generator=generator))
    query_vectors = _unit(keys[truth] + 0.6 * query_noise)
    started = time.perf_counter()
    index = ANCEvidenceIVFIndex(
        keys,
        clusters=512,
        train_size=32_768,
        block_size=1_024,
        build_block=4_096,
        seed=seed,
    )
    build_seconds = time.perf_counter() - started
    del keys, labels, prototypes

    reference_ids = []
    for query in query_vectors:
        reference = index.search(query, top_k=1, nprobe=0)
        reference_ids.append(int(reference.indices[0]))

    modes = [
        ("nprobe_1", 1, False),
        ("nprobe_4", 4, False),
        ("nprobe_16", 16, False),
        ("nprobe_64", 64, False),
        ("nprobe_128", 128, False),
        ("adaptive_min4", 4, True),
    ]
    rows = []
    for name, probes, adaptive in modes:
        latencies = []
        scanned = []
        actual_probes = []
        correct_target = 0
        exact_agreement = 0
        certified = 0
        max_decode_rows = 0
        for i, query in enumerate(query_vectors):
            started = time.perf_counter()
            result = index.search(
                query, top_k=1, nprobe=probes, adaptive=adaptive,
            )
            latencies.append((time.perf_counter() - started) * 1e6)
            scanned.append(result.stats.scanned)
            actual_probes.append(result.stats.probes)
            max_decode_rows = max(max_decode_rows, result.stats.max_decode_rows)
            certified += int(result.stats.certified)
            predicted = int(result.indices[0])
            correct_target += int(predicted == int(truth[i]))
            exact_agreement += int(predicted == reference_ids[i])
        rows.append({
            "mode": name,
            "target_top1": correct_target / queries,
            "packed_full_scan_agreement": exact_agreement / queries,
            "certified_queries": certified,
            "mean_probes": statistics.fmean(actual_probes),
            "mean_scanned": statistics.fmean(scanned),
            "scan_fraction": statistics.fmean(scanned) / n,
            "max_decode_rows": max_decode_rows,
            "p50_us": statistics.median(latencies),
            "p95_us": sorted(latencies)[min(queries - 1, int(0.95 * queries))],
        })
    return {
        "seed": seed,
        "n": n,
        "queries": queries,
        "dimension": dimension,
        "build_seconds": build_seconds,
        "resident_index_bytes": index.resident_bytes,
        "fp32_key_matrix_bytes": n * dimension * 4,
        "compression_ratio_vs_fp32_keys": (n * dimension * 4) / index.resident_bytes,
        "occupied_clusters": index.occupied_clusters,
        "modes": rows,
        "evidence_scope": "synthetic_clustered_address_scaling_not_language_retrieval",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--n", nargs="+", type=int, default=[100_000, 1_000_000])
    parser.add_argument("--queries", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        not args.seeds or len(set(args.seeds)) != len(args.seeds)
        or any(n < 2 for n in args.n) or args.queries < 1
    ):
        parser.error("require unique seeds, n>=2, and queries>=1")
    results = [
        run(seed, n, args.queries)
        for n in args.n
        for seed in args.seeds
    ]
    modes = sorted({row["mode"] for result in results for row in result["modes"]})

    def mean_metric(mode: str, key: str) -> float:
        return statistics.fmean(
            next(row for row in result["modes"] if row["mode"] == mode)[key]
            for result in results
        )

    summary = {
        "schema_version": "anc-evidence-certified-ivf-v1",
        "runs": results,
        "aggregate": {
            mode: {
                "mean_target_top1": mean_metric(mode, "target_top1"),
                "mean_packed_full_scan_agreement": mean_metric(
                    mode, "packed_full_scan_agreement",
                ),
                "mean_scan_fraction": mean_metric(mode, "scan_fraction"),
                "mean_p50_us": mean_metric(mode, "p50_us"),
            }
            for mode in modes
        },
        "evidence_scope": "synthetic_clustered_address_scaling_not_language_retrieval",
    }
    rendered = json.dumps(summary, allow_nan=False, sort_keys=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
