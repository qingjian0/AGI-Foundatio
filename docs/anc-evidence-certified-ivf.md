# ANC packed evidence index with certificate-guided adaptive IVF

## Motivation

The exact evidence bank scans every stored address on each query at O(Nd). This is the correct small-bank oracle but scales linearly with the archive. The new backend uses PyTorch only and adds no NumPy dependency to the package.

## Implementation

- Each unit semantic address is quantized to symmetric INT4 and packed two values per byte.
- A bounded sample trains spherical IVF centroids.
- The index keeps packed codes, original row IDs, centroids, offsets, nonempty-list IDs and one maximum angular radius per cluster.
- Query scanning decodes only selected inverted lists, in fixed-size blocks.
- ANCEvidenceBank.build_ivf_index(compress=True) replaces resident FP32 semantic keys with the packed index. Raw byte notes and replay order remain in the bank.
- A write first materializes compressed keys and invalidates the index, preserving mutability. Rebuilding restores compression.
- Serialization materializes semantic keys, preserving the existing archive schema.

## Certificate-guided adaptive probing

For unit centroid c, unit query q, cluster maximum angular radius theta, and any member x in that cluster:

    angle(c, x) <= theta
    q dot x <= cos(max(0, angle(q, c) - theta))

The search handles a zero query as a deterministic all-tie case by returning the smallest original IDs without scanning, and otherwise probes clusters in descending upper-bound order and stops only when the current kth retrieved score is strictly larger than the maximum remaining upper bound. It therefore returns the exact top-k for the packed INT4 codebook while potentially scanning fewer than all clusters. If the bound is inconclusive, it continues. A small float32 guard inflates the stored angular radius and lowers the query-centroid angle before computing the cap. The guarantee concerns packed vectors, not original FP32 addresses or semantic relevance.

The default bank/index build parameters are 512 centroids, a 32,768-key training sample and a 1,024-row decode block, based on the synthetic 100K/1M scale pilot. Default query routing is fixed four-probe; certified adaptive probing is opt-in because it is a little slower on the measured sample.

## Validation

The dedicated CPU workflow runs packed-code/full-probe parity, bounded decode blocks, deterministic tie ordering, adaptive certificate parity against exhaustive packed search, compressed bank mutation/rebuild, serialization round-trip, and a complete ANC query-probe/retrieval/replay path. It also runs three seeds at 100K and 1M synthetic clustered addresses, comparing 1/4/16/64 probes and certified adaptive probing.

The corrected matched CPU scale study uses unit-sphere perturbations, seeds 17/29/43, 16 queries per seed, 512 centroids, a 32,768-key training sample and a 1,024-row decode block. Results from CI run https://github.com/qingjian0/AGI-Foundatio/actions/runs/50617090220 and artifact https://github.com/qingjian0/AGI-Foundatio/actions/runs/50617090220/artifacts/17362596708:

| Archive size | Packed index bytes | FP32 key bytes | Compression | Four-probe packed-full-scan agreement | Four-probe target Top-1 | Scan fraction | P50 query latency |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100K × 32 | 2.08 MB | 12.8 MB | 6.17× | 100% (48/48) | 85.4% | 0.80% | 0.69 ms |
| 1M × 32 | 20.08 MB | 128 MB | 6.38× | 100% (48/48) | 35.4% | 0.84% | 1.92 ms |

The certificate-guided adaptive route also matched the packed exhaustive Top-1 for all 96 queries. It used 5.73 clusters on average at 100K and 6.35 at 1M, scanning 1.13% and 1.33% respectively; its P50 was 0.82 ms and 2.59 ms. On this benchmark it is slightly slower than fixed four-probe, which happened to match the exhaustive packed scan for every sampled query. Keep fixed four-probe as the speed default and certified adaptive search as an optional exactness-oriented mode for harder distributions. One-probe was faster but did not match the packed exhaustive answer in all cases (83.3% aggregate agreement).

The streaming Top-K merge bounds temporary candidate storage to approximately one decode block plus K rather than retaining and repeatedly concatenating all scanned scores. It passed unit and end-to-end tests; CI reports persistent array/tensor storage, not process peak RSS, so no peak-memory claim is made. The benchmark is synthetic clustered-vector retrieval, not natural-language retrieval or an ANC long-context capability result.

## Research alignment

- NoteBank (arXiv:2610.15715, 2026-10-11) selects distinctive spans from completed chunks using native key features, stores original token IDs with per-layer/head compact native-query addresses, then retrieves and replays evidence through the same recurrent backbone. Its 1M-token RULER results are specific to its evaluated pretrained backbones. https://arxiv.org/abs/2610.15715
- Memory Caching (ICML 2026) caches recurrent hidden-state checkpoints and offers sparse selective/gated variants. https://proceedings.mlr.press/v306/behrouz26a.html
- ATLAS (ICML 2026) identifies memory capacity, online-only updates and memory management as separate limitations. https://proceedings.mlr.press/v306/behrouz26b.html
- Harness the Memory (arXiv:2608.15008) finds no single memory substrate dominates every operating regime and motivates routing by task and scale. https://arxiv.org/abs/2608.15008

## Remaining gates

1. Compare PyTorch IVF with exact FP32, exact packed scan, existing NumPy IVF and a high-quality ANN library on the same CPU and query set.
2. Measure process peak RSS, not only persistent tensor bytes.
3. Validate addresses from trained ANC on held-out real-text documents.
4. Add a distinctive-span writer with non-overlapping sentence-aware segments; the current bank still writes fixed chunks.
5. Measure end-to-end latency including host/device movement, replay and generation.
6. Evaluate multiple evidence, multi-hop, updates, contradictions and long-range position strata.
7. Profile GPU/fused kernels only after CPU recall/quality gates pass.