# Packed INT4 adaptive gain: paired CPU experiment

This standalone extension keeps the original fixed-gain-14 baseline and
uses the same database generation, noisy queries, seeds, spherical IVF
training samples, 256 centroids, four-probe budget and 256-row decoding
limit. The benchmark fixture retains raw keys to run the paired oracles;
the index itself contains no FP32 full-key array.

* **fixed14:** clip round(14*x) to signed -7..7.
* **absmax:** gain 7/max(abs(x)); choose scaling from the key alone.
* **cosgrid:** maximize cosine similarity between the original key and
  its quantized unit direction among 13 absmax-relative gain candidates
  and the fixed14 baseline. This is a small finite-grid search, not a
  proof of globally optimum scalar quantization. It uses no query or
  target labels; including fixed14 makes the per-key cosine objective
  nondecreasing up to numerical rounding.

Positive scalar factors cancel in normalized cosine scoring, so default
adaptive codes **do not store per-vector scales at query time**.
Optional `--retain-scales` retains one float16 inverse gain (+2 bytes/key)
only for approximate unnormalized reconstruction/provenance, and never
changes the normalized retrieval calculation. This zero-scale format
is not a drop-in representation of unnormalized dot products, Euclidean
distance or exact reconstruction. Recorded aggregate retrieval results
(18 large rows) matched exactly between the retained and omitted
variants, and regression asserts exact packed codes, sorted IDs and
query outputs against the metadata-enabled version.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/jot_ivf_scale.py --regression-only
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/jot_ivf_scale.py --n 16384 100000 1000000 --queries 128 --retain-scales
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/jot_ivf_scale.py --n 100000 1000000 --queries 128
```

Environment: local CPU, NumPy 2.3.5, BLAS threads=1.
All tests and the paired synthetic benchmarks ran successfully; no GPU.
Raw metrics are in `scripts/jot_ivf_scale_results.json`.

| Size | Fixed14 | Absmax | Cosgrid | Raw FP32 oracle |
|---:|---:|---:|---:|---:|
| 16,384 | 346/384 | 352/384 | 356/384 | 356/384 |
| 100,000 | 277/384 | 293/384 | 291/384 | 302/384 |
| 1,000,000 | 168/384 | 183/384 | 184/384 | 196/384 |

All four-probe modes matched their own INT4 full-scan oracle for every
query (384/384 per mode per size). At a million keys, absmax improves
target retrieval from 43.75% to 47.66% (+3.91 percentage points) and
cosgrid to 47.92% (+4.17 points), still below FP32 (51.04%). At 100K,
absmax improves from 72.14% to 76.30%, and cosgrid to 75.78%.
Cosgrid improves the cosine reconstruction objective, but is **not**
uniformly better on actual retrieval than absmax. At seed 29 in the
16K pilot, absmax even regressed from fixed14's 116 hits to 114.
All seed-level rows, including these regressions, are retained.

The adaptive default stores the same 16B packed code per 32-dimensional
key and no float16 scale; other memory stays per-index, with a few bytes
of variation in the nonempty-list IDs. At 1M keys the three modes occupy
about 20.037MB (persistent arrays only, not process RSS); optional scale
metadata costs 2MB. Decoded query key tensor peaks at 256x32x4 bytes,
not the whole temporary allocation peak.

At 1M, encoding absmax took approximately 0.27–0.35s and cosgrid
2.1–2.3s on this local machine. The latter is a much costlier encoder.
Timing was a single query pass with concurrent CPU activity, not an
isolated repeated performance trial. Therefore the simplest absmax
mode is a promising speed/quality candidate, and cosgrid is a reference
candidate; neither is promoted as a universally superior architecture.
Future work: larger independent semantic data, per-query confidence
calibration, ANN speed and memory profiling, GPU kernel optimization,
and retrieval integration, none verified here.
