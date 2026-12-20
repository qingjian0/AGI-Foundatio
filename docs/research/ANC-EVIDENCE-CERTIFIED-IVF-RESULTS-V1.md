# ANC certified IVF scale results — corrected unit-sphere benchmark

Date: 2026-12-20  
Branch: \`feat/anc-evidence-certified-ivf-v1\`  
Commit under validation: \`5f718085f33a9303fb9a7083c6241e80b0234eb8\`  
CI: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50617090220  
Artifact: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50617090220/artifacts/17362596708

## Reproducible protocol

- PyTorch 2.7.1 CPU, one OpenMP/MKL thread.
- 32-dimensional unit vectors generated around 256 random unit prototypes.
- Key noise and query noise are independently normalized to the unit sphere, matching the earlier NumPy pilot's perturbation construction.
- Seeds 17, 29, 43; 16 queries per seed per corpus size.
- Corpus sizes 100,000 and 1,000,000.
- 512 spherical IVF centroids; 32,768 sampled keys for centroid training; 1,024-row decode blocks.
- Compare fixed nprobe 1/4/16/64/128 and certificate-guided adaptive probing with a minimum of four clusters.
- Accuracy is measured against the planted source key and against exhaustive Top-1 over the same packed INT4 codebook. These are separate metrics.

## Results

| Corpus size | Index bytes | FP32 key matrix | Compression | nprobe | Target Top-1 | Agreement with packed full scan | Fraction scanned | P50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100K | 2,075,747 | 12,800,000 | 6.17× | 1 | 75.0% | 85.4% | 0.24% | 0.28 ms |
| 100K | 2,075,747 | 12,800,000 | 6.17× | 4 | 85.4% | 100% | 0.80% | 0.69 ms |
| 100K | 2,075,747 | 12,800,000 | 6.17× | adaptive ≥4 | 85.4% | 100% | 1.13% | 0.82 ms |
| 1M | 20,075,773 | 128,000,000 | 6.38× | 1 | 37.5% | 81.3% | 0.24% | 0.61 ms |
| 1M | 20,075,773 | 128,000,000 | 6.38× | 4 | 35.4% | 100% | 0.84% | 1.92 ms |
| 1M | 20,075,773 | 128,000,000 | 6.38× | adaptive ≥4 | 35.4% | 100% | 1.33% | 2.59 ms |

Aggregate over all six seed/size groups:
- Fixed 4-probe packed-full-scan agreement: 100%.
- Fixed 4-probe target Top-1: 60.4%.
- Adaptive certified packed-full-scan agreement: 100%.
- Adaptive mean scan fraction: 1.23%; mean P50: 1.70 ms.
- Fixed 4-probe mean scan fraction: 0.82%; mean P50: 1.31 ms.

The four-probe setting exactly matched the exhaustive packed-code Top-1 for all 96 sampled queries. This is a measured property of this synthetic workload, not a universal guarantee for arbitrary corpora or semantic queries. One-probe was faster but missed the exhaustive packed answer in some cases. The adaptive route provides a correctness certificate for the packed codes; on this sample it examined more rows and was slower than fixed four-probe, so it remains optional.

## Engineering result

The bank now supports a compressed INT4 semantic index and streaming Top-K merges. Query-side candidate storage is bounded by approximately one decode block plus K; the previous adaptive implementation repeatedly concatenated all prior scores at every cluster. Unit tests cover full-scan parity, deterministic ties, decode-block bounds, certificate parity, compressed-bank mutation/rebuild, serialization and ANC-native replay.

Persistent index bytes are reported, not process RSS. Construction temporarily holds packed vectors, centroid-training samples, labels and sort arrays; peak allocator/process memory has not been measured.

## Interpretation and next gate

This establishes a usable compressed retrieval backend and a correctness-preserving probe policy on a synthetic clustered-vector task. It does not establish semantic retrieval, model reasoning, or AGI. The next capability gate is to build an address archive from independently held-out real text, then compare recurrent-only ANC, packed IVF, no-read, shuffled binding, random and oracle retrieval under equal context and compute budgets. The current 35.4% target Top-1 at 1M also shows that fixed semantic addresses lose target-identification quality as distractors grow; an address-training/quantization co-design is still needed.
