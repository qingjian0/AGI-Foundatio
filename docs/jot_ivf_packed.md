# Resident packed INT4 IVF reference

This research branch adds a standalone synthetic NumPy benchmark to the
prior CPU IVF reference in `scripts/jot_ivf.py`. That script keeps a decoded
float32 matrix and a cluster-sorted copy resident. This prototype stores
two signed four-bit quantized values per uint8 byte (32-dimensional keys
use 16 bytes), stable original int32 IDs, centroid float32 vectors,
list offsets, and nonempty-list IDs. Query scoring only decodes selected
lists in bounded 256-row blocks. It does not store a full decoded
database or an FP32 backup in the index. It uses the prior quantization
rule (quantizer gain 14, signed levels -7..7; 15 of 16 codes in use).
Tie-breaking selects the smallest original ID on exact score ties.
Construction uses sampled decoded keys and temporary label/sort storage;
the synthetic evaluation fixture initially materializes FP32 keys to
calculate a separate raw-key oracle before deleting them. The prototype
does not measure allocator or process peak memory.

## Reproduce

On Python with NumPy installed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/jot_ivf_packed.py --regression-only
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/jot_ivf_packed.py --n 100000 1000000 --queries 128
```

Regression covers packed storage, zero-vector normalization, tied results,
empty clusters, all-probe agreement against a decoded full-scan reference,
and the maximum decode block size. Each benchmark row reports target hits,
agreement with both FP32 and packed full-scan oracles, per-query latency
quantiles (not batch throughput), candidate count, and persistent NumPy
array bytes. Seeds are 17, 29, 43. Index construction uses 256 learned
spherical IVF centroids and a 16,384-vector training sample. Each seed
has 128 noisy in-memory target queries, not semantic or held-out text.

## Local CPU pilot (NumPy 2.3.5; BLAS one thread)

| keys | probes | target hits /384 | packed oracle agreement /384 | raw FP32 oracle target hits /384 | persistent array bytes | P50 range by seed (us) | P95 range by seed (us) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 4 | 277 | 384 | 302 | 2,036,864 | 266–272 | 453–466 |
| 1,000,000 | 4 | 168 | 384 | 196 | 20,036,848–20,036,872 | 2,383–2,953 | 4,570–8,089 |

Maximum decoded key tensor in both runs: 256 rows, 32,768 bytes
(the full temporary working set can be larger). Packed code arrays are
1,600,000 and 16,000,000 bytes respectively. Including IDs and index arrays,
these are about 6.28x and 6.39x smaller than a bare FP32 key matrix.
The synthetic target accuracy is lower than the FP32 oracle and drops
with load; exact agreement with the packed oracle does not imply
correct semantic retrieval. Per-query block decoding is much slower than
the previous uncompressed IVF path on its prior CI machine; the hardware,
query samples and measurement method differ, so do not infer a measured
speedup or ratio from that cross-run comparison. This is a CPU reference
pilot, not a fused kernel or model throughput result.

Remaining: independent semantic and multihop datasets, held-out query
calibration, edit/delete/anti-forgetting, independent repeated timing
with same-hardware FP32 and decoded-IVF controls, process peak memory,
GPU kernels and training integration. No paid GPU execution.
