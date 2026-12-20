# ANC Persistent Local Traversal — matched scale results v1

Date: 2026-12-20  
Branch: research/anc-persistent-local-traversal-v1  
CI: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50618614035  
Artifact: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50618614035/artifacts/17362871980

## Scope

This is a CPU routing prototype over the ANC packed-INT4 IVF index. It adds:
- a k-nearest-centroid adjacency graph (only C×C, not an N×N note graph);
- a caller-owned per-conversation cursor storing the last cluster and query;
- global IVF-4 anchoring for a new stream;
- local routing over the cursor cluster and adjacent centroids for subsequent queries;
- global re-anchoring when query drift, local score, or local margin fails the configured gates;
- a bank-attached adapter that maps selected IVF row IDs back to EvidenceHit and allows the existing ANCEvidenceBank.replay_tokens() to replay original source bytes.

The prototype does not yet learn utility geometry or write boundaries. The benchmark is synthetic, not a language or reasoning evaluation.

## Matched protocol

- 100,000 records, 32-dimensional unit vectors, 512 IVF centroids, 32,768-key centroid training sample, 1,024-row decode blocks.
- Seeds 17, 29, 43.
- Four independent query streams, 32 queries per stream, 128 queries per seed.
- Each stream walks through neighbouring coarse clusters. The abrupt-shift condition jumps to an unrelated random cluster every eighth query.
- Every method receives the same pre-generated queries.
- Reference is exhaustive Top-1 over the same packed INT4 codebook.
- Compare global IVF-4 with persistent local routing using 1, 2, or 4 local clusters.
- Timings are single-run CPU P50/P95 from GitHub Actions, not production serving SLOs.

## Results

### Correlated streams

| Router | Packed full-scan agreement | Mean scan fraction | P50 | P95 | Mean centroid evaluations |
|---|---:|---:|---:|---:|---:|
| Global IVF-4 | 99.74% | 0.685% | 0.386 ms | 0.441 ms | 507 |
| Persistent local k=1 | 98.44% | 0.322% | 0.147 ms | 0.471 ms | 326 |
| Persistent local k=2 | 98.96% | 0.438% | 0.223 ms | 0.468 ms | 326 |
| Persistent local k=4 | 99.22% | 0.654% | 0.376 ms | 0.467 ms | 326 |

At k=2, P50 is about 42.3% lower and the mean scan fraction about 36.1% lower than global IVF-4, while packed full-scan agreement falls by 0.78 percentage points. P95 is approximately 6.1% higher, so the speedup is a median-path result rather than a tail-latency win.

### Abrupt topic shifts every eight queries

| Router | Packed full-scan agreement | Mean scan fraction | P50 | P95 | Mean centroid evaluations |
|---|---:|---:|---:|---:|---:|
| Global IVF-4 | 98.96% | 0.745% | 0.393 ms | 0.447 ms | 507 |
| Persistent local k=1 | 97.14% | 0.371% | 0.152 ms | 0.485 ms | 381 |
| Persistent local k=2 | 97.40% | 0.482% | 0.236 ms | 0.479 ms | 381 |
| Persistent local k=4 | 97.40% | 0.715% | 0.405 ms | 0.490 ms | 381 |

At k=2, P50 is about 40.1% lower and scan fraction about 35.3% lower, but packed full-scan agreement is 1.56 percentage points below global IVF-4. P95 is about 7.1% higher. This is a measurable speed/accuracy trade-off, not a universal retrieval improvement.

## Interpretation

- k=1 is the fastest setting but incurs the largest retrieval-quality loss.
- k=2 is the current Pareto candidate for streams with correlated query locality. It saves roughly 35–36% of candidate scans and 40–42% median latency in this synthetic protocol.
- k=4 approaches the scan volume of global IVF-4 and does not retain a useful latency advantage.
- Global re-anchoring occurs on initial queries and after confidence/drift gates fail. The controller therefore remains a routing hint, not a replacement for evidence checks.
- P95 does not improve. A practical serving system would need request batching, compiled centroid scoring, and a tail-aware routing budget before considering this default.
- The bank-attached retrieve_evidence() adapter maps selected rows to raw note IDs, positions and scores; the original span is replayed by bank.replay_tokens(). Tests cover mapping and rejection of an index after bank mutation.

## Validation

Run 50618614035 passed:
- Ruff on the traversal module, test module and benchmark.
- Four traversal tests plus the packed IVF regression suite.
- Three-seed correlated-stream benchmark and three-seed abrupt-shift benchmark.
- CI artifact upload.

The bank-attached evidence mapping, original-span replay adapter and stale-index guard were added in commit adcd3535b19245166076fc56f79f8235d91ac736. Latest branch-head CI run https://github.com/qingjian0/AGI-Foundatio/actions/runs/50618808718 passed Ruff, the traversal plus IVF test suites, both stream benchmarks, and artifact upload.

## Promotion decision

Keep global IVF-4 as the default. Keep persistent local k=2 as an optional session router for correlated streams after the caller explicitly retains a cursor. Do not use it as a universal index replacement: the synthetic benchmark shows lower median work but lower agreement and worse P95, and it does not test natural-language evidence, multiple supporting facts, contradictions, or real ANC answer-token quality.

## Next gates

1. Complete CI on the latest commit, including evidence-hit mapping, original-byte replay and stale-index tests.
2. Run on real ANC-native addresses from held-out documents and multiple complementary evidence spans.
3. Train a utility estimator using answer-token NLL reduction after replay as a delayed target; test whether utility-aware graph edges beat cosine-centroid neighbours.
4. Measure end-to-end latency including ANC query probing, traversal, host memory movement, raw-span replay, and answer generation.
5. Measure process peak RSS and query-stream tail latency.
6. Promote only if held-out answer quality remains within a predeclared tolerance and the end-to-end cost reduction persists.
