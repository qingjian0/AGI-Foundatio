# Budget-balanced IVF nprobe pilot (2026-12-20)

Protocol: use seed 17 only for selecting among 3 centroid-score features and symmetric low/high probe allocations. Test seeds 29,43 are held out (128 queries each). Each batch has exactly mean nprobe 2 or 4. Unit-normalized synthetic data, cosine retrieval, adaptive INT4 from parent b68336d.

The pilot precomputes ranked prefix results through maximum nprobe and simulates allocation by within-batch query margin ranking. Reported candidate scan counts are counterfactual selected-prefix counts, **not measured execution latency or online scheduling throughput**. No persistent index bytes are added.

Run:
```bash
OPENBLAS_NUM_THREADS=1 python scripts/jot_ivf_nprobe.py --n 16384 100000 1000000 --queries 128
```

Held-out results (fixed/adaptive, target hits at each equal budget): 16K 230/256 both; 100K 193/256 both; 1M 133/256 both. All held-out result sets agree 256/256 with their packed oracle. Million-key nprobe 2 fixed vs adaptive candidate means 8533.76 vs 8298.36; nprobe 4 16362.27 vs 16040.63. Fixed 2 vs fixed 4 yields 47.84% fewer counted candidates with identical target hits on this sample. Do not infer general quality parity, semantic recall, wall-clock speedup, or online adaptive benefit. Do not promote the adaptive strategy; expand held-out datasets and implement real bounded-budget online retrieval before any claim. Raw calibration and held-out rows archived separately. NumPy local experiment, not remote CI.
