# ANC-Ω stage evidence ledger — 2026-12-20

This is evidence, not a release or a change to acceptance thresholds. Research branches remain separate. All test claims refer to exact commits/settings and no model-scale speed extrapolation is authorized.

| Item | Exact evidence | Result/limitation |
| --- | --- | --- |
| Dense slot scans + paired training | 4c70916a58278101e7512d70fc0cc0d8a15a5c25; Actions 50573811912 | PASS 3x80 steps, 3072 synthetic maps, max weight error 1.33e-15. CPU FP64. |
| Sparse segmented slot scans | f9abb699a3c6cc743cd62f0ff6250165edd824ce; Actions 50574108782 | PASS 18 gradient cases with zero/full gates and collisions, 240 paired steps and all existing regressions; max gradient error 3.55e-15. |
| Sparse write benchmark CPU | same run | B=2,V=4,T=2048,S=4096 median 615.88x vs intentionally materialized dense scan; S=32,T=1024 median 0.61x. No RSS, GPU or whole-model speed measurement. |
| Independent mathematical audit | scripts/slot_sparse_independent_audit.py and reports/slot_sparse_independent_audit.json | 21 groups, 1674 finite differences, max 1.0142e-10; rerun JSON exactly matched. 4 extended non-power-of-2 cases max 4.44e-16. FP16 counterexample T=8193, beta=0.0001000166, init=0,v=1: old NumPy estimate .25 vs FP64 .559337911. |
| FP32 minimum internal accumulator | aff3e98fbce76e5a0e41edef1b4fa14e9c550950; Actions 50574402068 | PASS real CPU PyTorch: T8193 with initial .25, value .75, beta approx 1e-4 (similar mechanism, distinct from independent audit fixture); FP16 error 1.162e-4, BF16 error 1.366e-3, low precision VJP within dtype-aware tolerance; 240 paired FP64 steps and all original regressions pass (weight max 1.832e-15). Retest S4096 median 565.77x, S32 median 0.48x, confirming shape-dependent microbenchmark. |
| Geometry static/adaptive | ed0db25f7fe5e7fb0ac92dc1dfc4c5c0af1e7b79 | 324 configurations, 1,575,936 current-key checks. Delta vs adaptive global clip unedited MSE 1.487950→1.395773; all MSE 1.226731→1.086247. Fixed cap 1.2 stronger overall; low-correlation over-capacity counterexample retained. Local NumPy, not integrated model. |
| Packed adaptive INT4 | b68336dd885fad35c27dff6fbafc5878943071e3 | 1M synthetic target hits 168→184/384, FP32 196/384. Index ≈20.037 MB (arrays only), no persistent per-key scale. Local NumPy. |
| nprobe counterfactual | 38aca835b378fadc5e77b8cb8681753e3a5ee716 | separate calibration seed, two held-out seeds. 1M nprobe=2 and 4 both 133/256 target hits; simulated 47.84% fewer selected candidates, no measured query latency gains. Adaptive no accuracy gains. |
| #59 approval gate regression | 1ac854a, b45c196, 8946e4c | isolated Python tests passed for synthetic evidence; production approval count 0/14. Full training/pytest not executed. |
| #59 CPU checkpoint staging | b89805a19916d6bf1808901e0696131130b08ac2 | 5 simulated control flows pass; same upstream #52 block. No real GPU memory evidence or new CI. |
| #56 release | f7ee72727e7bd65ec8faae3c0410e0e218ef49cd | notebook syntax passes; still pinned to old #59 f89ea08. No production approval and real released corpus, no GPU end-to-end. Do not move production pin until real release. |

Open gates: production corpus approval/evidence, full trainer tests, actual GPU/CUDA deterministic scatter behavior, end-to-end semantic retrieval and model quality, peak memory and real latency, 100M training and full target-scale context/throughput. The empty sparse sequence returns initial by identity; beta/values do not have connected autograd outputs for empty inputs. Preserve or explicitly redefine its contract before changing.

Next engineering decision: use measured dense-vs-sparse dispatch based on actual device/shape, not arbitrary threshold; implement fused segmented scan, exact chunk carry and bounded backward storage; re-evaluate geometry with unique-key statistics; calibrate packed search on independent semantic data with actual online budgets. Stage not fully accepted.
