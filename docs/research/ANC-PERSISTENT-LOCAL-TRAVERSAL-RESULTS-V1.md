# ANC Persistent Local Traversal — matched scale results v1

Date: 2026-12-20
Branch: `research/anc-persistent-local-traversal-v1`
Latest matched benchmark: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50618766898
Latest benchmark artifact: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50618766898/artifacts/17363212164
Latest source-validation run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50618808718
Earlier baseline run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50618614035

## Scope and protocol

This CPU prototype adds a per-conversation persistent retrieval cursor over the ANC packed-INT4 IVF index:
- k-nearest-centroid adjacency graph with C×C storage, not an N×N note graph;
- caller-owned cursor storing last cluster and query;
- global IVF-4 anchoring for a new stream;
- bounded local routing for subsequent queries;
- global re-anchoring when query drift, local similarity, or local margin gates fail;
- mapping from selected IVF rows to ANC EvidenceHit records and replay of original source bytes;
- stale-index rejection after an evidence-bank write.

Matched workload:
- 100,000 records, 32-dimensional unit vectors, 512 IVF centroids, 32,768-key centroid training sample, 1,024-row decode blocks.
- Seeds 17, 29, 43; four streams per seed; 32 queries per stream; 384 queries per scenario.
- Correlated streams walk adjacent coarse clusters.
- Abrupt-shift streams jump to an unrelated occupied cluster every eighth query.
- Every router receives the same pre-generated queries.
- Global IVF-4 is the reference; local K1/K2/K4 search one, two, or four local clusters.
- Target Top-1 is planted source-note recovery. Packed-full-scan agreement is agreement with exhaustive ranking over the same INT4 codebook. Neither metric is language-answer accuracy.

## Latest benchmark results (run 50618766898)

### Correlated streams

| Router | Target Top-1 | Packed full-scan agreement | Mean scan fraction | P50 | P95 | Mean centroid evaluations |
|---|---:|---:|---:|---:|---:|---:|
| Global IVF-4 | 99.74% | 99.74% | 0.685% | 1.059 ms | 1.145 ms | 507 |
| Persistent local K1 | 98.44% | 98.44% | 0.322% | 0.416 ms | 1.271 ms | 326 |
| Persistent local K2 | 98.96% | 98.96% | 0.438% | 0.643 ms | 1.275 ms | 326 |
| Persistent local K4 | 99.22% | 99.22% | 0.654% | 1.074 ms | 1.284 ms | 326 |

### Abrupt topic shifts every eight queries

| Router | Target Top-1 | Packed full-scan agreement | Mean scan fraction | P50 | P95 | Mean centroid evaluations |
|---|---:|---:|---:|---:|---:|---:|
| Global IVF-4 | 98.96% | 98.96% | 0.745% | 1.064 ms | 1.156 ms | 507 |
| Persistent local K1 | 97.14% | 97.14% | 0.371% | 0.422 ms | 1.273 ms | 381 |
| Persistent local K2 | 97.40% | 97.40% | 0.482% | 0.652 ms | 1.269 ms | 381 |
| Persistent local K4 | 97.40% | 97.40% | 0.715% | 1.090 ms | 1.272 ms | 381 |

K2 reduces P50 by about 39.3% on correlated streams and 38.7% on abrupt-shift streams; mean scan fraction falls about 36.1% and 35.3%. The trade-off is 0.78 and 1.56 percentage points lower packed-oracle agreement. P95 is higher than global IVF-4 in both scenarios. K1 is faster but less accurate; K4 approaches global scan volume and offers no median speed advantage.

Absolute timing differs from the earlier baseline run on the same runner class, so latency is sensitive to shared-runner noise. Scan fractions and the speed/accuracy trade-off are the more stable observations.

## Validation

- Latest source-validation run 50618808718 passed Ruff, traversal tests, packed-IVF regression tests, correlated and abrupt-shift benchmarks, and artifact upload.
- Tests cover initial global anchor, local movement, abrupt re-anchor, mapping to raw note IDs and positions, original-byte replay, stale-index rejection after writes, and valid non-self centroid neighbours.
- Latest benchmark run 50618766898 passed both three-seed stream benchmarks and artifact upload.

## Promotion decision

Keep global IVF-4 as the default. Keep persistent local K2 as an opt-in session router for correlated streams after the caller retains a cursor. This is a median-latency optimization with a measurable accuracy and P95 trade-off, not a universal index replacement. Value-aware neighbourhood learning remains unimplemented.

Evidence is limited to synthetic clustered vectors. It does not validate natural-language retrieval, complementary multi-evidence selection, long-context retention, answer quality, or AGI.

## Next gates

1. Build addresses from independently held-out real-text documents using the trained ANC encoder.
2. Compare global IVF-4, local K1/K2/K4, exact packed scan, and exact FP32 search on identical query streams.
3. Measure answer-token NLL and evidence-set recall on multi-hop and complementary-fact tasks.
4. Add versioned updates, contradictions, and multiple evidence streams.
5. Measure process peak RSS and end-to-end latency including retrieval, replay, and generation.
6. Learn neighbourhood edges from delayed marginal answer utility while preventing future-query leakage into write-time features.
