"""Matched 32-D clustered synthetic retrieval at 100K/1M keys.

Use the same generator as jot_ivf.py, with the FP32 oracle compared to fixed
legacy, adaptive row-max and cosine-optimized INT4 on identical keys and queries. A latency
sample invokes one query per call; bulk throughput is reported separately.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from agi_ai.jot_resident_ivf import PackedIVF


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def generate(n, seed, count=512):
    rng = np.random.default_rng(seed)
    def noise(k):
        return unit(rng.standard_normal((k, 32), dtype="f"))
    keys = unit(noise(256)[rng.integers(256, size=n)] + .5 * noise(n))
    truth = rng.choice(n, count, replace=False)
    queries = unit(keys[truth] + .6 * noise(len(truth)))
    return keys, queries, truth


def exact_float(keys, queries, block_rows=4096):
    best = np.full(len(queries), -np.inf, dtype=np.float32)
    ids = np.full(len(queries), -1, dtype=np.int32)
    for start in range(0, len(keys), block_rows):
        for offset in range(0, len(queries), 128):
            rows = slice(offset, offset + 128)
            scores = queries[rows] @ keys[start:start + block_rows].T
            local = scores.argmax(axis=1)
            value = scores[np.arange(len(local)), local]
            take = value > best[rows]
            best[rows][take] = value[take]
            ids[rows][take] = start + local[take]
    return ids


def compare(actual, ref, truth):
    return {
        "hits": int((actual == truth).sum()),
        "agreement_with_reference": int((actual == ref).sum()),
        "corrected_reference_errors": int(((actual == truth) & (ref != truth)).sum()),
        "new_errors_vs_reference": int(((actual != truth) & (ref == truth)).sum()),
    }


def run_case(n, seed, count, probes, latency_count):
    kys, queries, truth = generate(n, seed, count)
    started = perf_counter()
    raw = exact_float(kys, queries)
    result = {"seed": seed, "keys": n, "query_count": count, "dimensions": 32,
              "fp32_hits": int((raw == truth).sum()), "fp32_payload_bytes": kys.nbytes,
              "fp32_bulk_query_us": (perf_counter() - started) * 1e6 / count,
              "codecs": {}}
    for codec in ("fixed", "adaptive", "cosine"):
        started = perf_counter()
        index = PackedIVF.from_keys(kys, codec=codec, seed=seed)
        build = perf_counter() - started
        entry = {"build_s": build, "resident_payload": index.resident_bytes,
                 "resident_total_bytes": sum(index.resident_bytes.values()),
                 "modes": {}}
        ref = None
        for p in [0, *probes]:
            started = perf_counter()
            actual = index.search(queries, probes=p)
            mean_us = (perf_counter() - started) * 1e6 / count
            if ref is None:
                ref = actual.ids
            assert actual.maximum_decoded_rows <= index.block_rows
            assert index.codes.nbytes == n * 16
            metrics = compare(actual.ids, raw, truth)
            metrics.update({"packed_reference": compare(actual.ids, ref, truth),
                            "bulk_mean_query_us": mean_us,
                            "scanned_mean": float(actual.scanned.mean()),
                            "maximum_decoded_rows": actual.maximum_decoded_rows})
            if p:
                latency = []
                for i in range(min(latency_count, count)):
                    stamp = perf_counter()
                    pred = index.search(queries[i:i + 1], probes=p)
                    latency.append((perf_counter() - stamp) * 1e6)
                    assert pred.ids[0] == actual.ids[i]
                metrics.update({"single_query_sample_count": len(latency),
                                "single_query_p50_us": float(np.percentile(latency, 50)),
                                "single_query_p95_us": float(np.percentile(latency, 95))})
            else:
                assert np.all(actual.scanned == n)
            entry["modes"][str(p)] = metrics
        result["codecs"][codec] = entry
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[100000, 1000000])
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    p.add_argument("--queries", type=int, default=512)
    p.add_argument("--probes", nargs="+", type=int, default=[4, 16])
    p.add_argument("--latency-count", type=int, default=128)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if min(args.sizes) < max(256, args.queries) or min(args.probes) < 1 or args.queries < 1 or args.latency_count < 1:
        p.error("invalid benchmark sizes")
    report = {"schema_version": "jot-resident-ivf-v1",
              "scope": "CPU synthetic noisy clustered keys, not natural-language retrieval",
              "environment": {"platform": platform.platform(), "numpy": np.__version__,
                              "python": platform.python_version(),
                              "openblas_num_threads": __import__("os").environ.get("OPENBLAS_NUM_THREADS"),
                              "omp_num_threads": __import__("os").environ.get("OMP_NUM_THREADS")},
              "cases": []}
    for n in args.sizes:
        for seed in args.seeds:
            row = run_case(n, seed, args.queries, args.probes, args.latency_count)
            report["cases"].append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            if args.output:
                report["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                report["process_peak_rss_scope"] = "whole process including raw keys, index construction and scoring"
                args.output.parent.mkdir(exist_ok=True, parents=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
