# ANC training backend, frontier, retrieval, and corpus evidence — 2026-12-23

## Provenance

- Experiment source commit: `499fdd6b72f6af3dcad2d61be4bfcc56e11d5d67`.
- The ancestry-sync commit `f6d1e4442dc50c995652799b9ebdbbe8837f140f` retained the experiment commit's exact tree.
- Runtime: GitHub-hosted Ubuntu CPU runners, Python 3.12, PyTorch 2.6.0+cpu, one OMP/MKL thread.
- Validation metric: lower `validation_final_bits_per_byte` (BPB) is better.
- Throughput and training seconds are harness-reported CPU measurements, specific to these workloads.

Runs:
- [ANC ridge real-text pilot](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940539) — 6/6 matrix jobs succeeded.
- [ANC corpus-budget scaling](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940498) — 6/6 matrix jobs succeeded.
- [ANC frontier scaling](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940565) — 6/6 matrix jobs succeeded.
- [ANC RLS architecture competition](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940549) — both Stable and RLS jobs succeeded.
- [ANC RLS unit regression](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940503) — 72 tests passed.
- [ANC finite-horizon certificate](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940593) — job succeeded.

## 1. Matched memory-backend comparison

Design:
- Seeds: 17, 29, 43.
- Widths: 32 and 64; 2 layers; group dimension 8; memory dimension 8.
- Context length 64; batch 2; 1,000 optimizer steps; 128,000 training tokens per run.
- Five backends compared at matched parameter count: serial, chunked, RLS, diagonal, diagonal-chunked.
- Every row used the same pinned training text hash and same held-out evaluation hash within its seed/width cell.

Mean across the three seeds:

| Width | Backend | Validation BPB | Training bytes/s |
|---:|---|---:|---:|
| 32 | serial | 4.1330 | 5,059 |
| 32 | chunked | 4.1330 | 9,541 |
| 32 | RLS | 4.1753 | 1,799 |
| 32 | diagonal | 4.2121 | 4,338 |
| 32 | diagonal-chunked | 4.2121 | 14,316 |
| 64 | serial | 3.8200 | 5,781 |
| 64 | chunked | 3.8200 | 10,741 |
| 64 | RLS | 3.9071 | 2,128 |
| 64 | diagonal | 3.9265 | 5,233 |
| 64 | diagonal-chunked | 3.9265 | 16,360 |

Interpretation:
- Chunked preserves serial BPB to the displayed precision and raises measured CPU throughput by 1.89x at width 32 and 1.86x at width 64.
- RLS is 2.81x and 2.72x slower than serial at widths 32 and 64, respectively. It also has worse BPB by 0.0423 and 0.0870.
- Diagonal-chunked is the fastest measured path in this small CPU run, about 2.83x serial throughput, but loses 0.0791 BPB at width 32 and 0.1065 BPB at width 64.
- For this language-model training objective and tested budget, chunked is the best quality/throughput trade-off among the five candidates. Retrieval-specific RLS results are reported separately below.

## 2. Single-document versus expanded-corpus comparison

Design:
- Width 128; 4 layers; group dimension 8; memory dimension 16.
- Context length 64; batch 2; 5,000 optimizer steps; 640,000 training tokens per run.
- Seeds 17, 29, 43 for each corpus condition.
- Single condition: pinned CPython tutorial introduction document.
- Expanded condition: six distinct pinned CPython tutorial documents concatenated into one training stream.
- Both conditions use the same separate held-out evaluation document and identical evaluation SHA-256.

| Training corpus | Seeds | Mean validation BPB | Sample SD | Mean training bytes/s |
|---|---|---:|---:|---:|
| Single document | 17, 29, 43 | 3.9617 | 0.0791 | 4,198 |
| Six-document expansion | 17, 29, 43 | 2.6617 | 0.0237 | 5,786 |

The six-document condition reduced mean validation BPB by 32.81% relative to the single-document condition at the same model size and training-token budget. The result supports document diversity for this controlled pilot; it does not establish the globally optimal 2B-token mixture or prove that these source proportions are optimal.

## 3. Frontier scaling: autograd versus certified adjoint

Design:
- Seeds: 17, 29, 43.
- Widths: 128 and 256; 4 layers; group dimension 8; memory dimension 16.
- Context length 64; batch 2; 1,000 optimizer steps; 128,000 training tokens per run.
- Matched comparisons: `autograd` and `certified-adjoint`, each paired with `chunked` or `diagonal-chunked`.
- All runs use the same pinned train and held-out evaluation hashes.

Mean across the three seeds:

| Width | Backend | Memory | BPB | Training bytes/s |
|---:|---|---|---:|---:|
| 128 | autograd | chunked | 3.55467 | 5,503 |
| 128 | certified-adjoint | chunked | 3.55467 | 2,457 |
| 128 | autograd | diagonal-chunked | 3.63882 | 7,492 |
| 128 | certified-adjoint | diagonal-chunked | 3.63882 | 2,771 |
| 256 | autograd | chunked | 3.53554 | 4,619 |
| 256 | certified-adjoint | chunked | 3.53554 | 1,920 |
| 256 | autograd | diagonal-chunked | 3.57800 | 5,888 |
| 256 | certified-adjoint | diagonal-chunked | 3.57800 | 2,031 |

Interpretation:
- Certified-adjoint matches autograd BPB to displayed precision for both memory paths and widths.
- For chunked memory, certified-adjoint throughput is 2.24x slower at width 128 and 2.41x slower at width 256.
- Diagonal-chunked improves throughput over chunked in these CPU measurements, but worsens BPB by approximately 0.0842 at width 128 and 0.0425 at width 256.
- The certified path currently demonstrates quality parity, not a training-speed win. A fused or otherwise optimized certified backward implementation is the next efficiency target.
- This experiment tests models with 252,996 and 767,812 parameters, not the formal 100M model.

## 4. Retrieval competition: StableMemory versus RLS

Design:
- Seeds: 17, 29, 43.
- ScalableANC with width 32, 2 layers, group dimension 8, memory dimension 8; 24,530 parameters for both full-memory candidates.
- 3,000 optimizer steps, staged curriculum up to 16 facts, 16 shared-prefix queries, and 32 exhaustive evaluation tables per seed.
- Exact-recall accuracy below is calculated from exhaustive query results, not from the sampled training-query accuracy.
- State size is the reported memory state in bytes.

| Facts | StableMemory exact recall | RLS exact recall | RLS gain |
|---:|---:|---:|---:|
| 1 | 100.00% | 100.00% | 0.00 pp |
| 2 | 97.40% | 99.48% | +2.08 pp |
| 4 | 86.72% | 95.05% | +8.33 pp |
| 8 | 68.36% | 80.60% | +12.24 pp |
| 16 | 43.49% | 48.76% | +5.27 pp |

Per-seed training-loop time averaged:
- StableMemory: 37.14 seconds.
- RLS: 64.27 seconds, 1.73x StableMemory time.

Reported memory state:
- StableMemory: 512 bytes.
- RLS: 2,048 bytes, 4x StableMemory.

Interpretation:
- RLS wins the exhaustive associative-recall metric at every tested fact count above one, with the largest gain at 8 facts.
- The gain costs 1.73x training-loop time and 4x memory-state bytes in this configuration.
- RLS is therefore a stronger specialist retrieval candidate in this test, while chunked remains the better general text-model memory backend under the matched language-model objective above.
- The result is a synthetic associative-recall experiment, not proof of real-world long-context retrieval, semantic memory, or general reasoning.

## 5. Mathematical, state, and replay checks

The finite-horizon workflow on the experiment source commit completed successfully:
- 163 passed in the error-bound, finite-horizon, affine-scan, matrix-scan, block-scan, and Newton-local-certificate group.
- The chunked/stable-memory/replay group completed with a clean 100% pytest result.
- 170 passed in the Tree VJP, shared-query, and RLS group.
- Exact checkpoint replay passed for serial, chunked, RLS, diagonal, and diagonal-chunked.
- The matched-budget unified competition evidence check passed.

The dedicated RLS unit workflow passed all 72 tests on the review branch and again on the integration branch. Main-branch Foundation validation also completed successfully after PR #102 was merged.

## 6. Promotion decisions and limits

- Keep chunked as the preferred default memory backend for the tested text-model training configuration.
- Keep RLS as a serious specialist candidate for associative retrieval: it beats StableMemory in the controlled 1–16 fact sweep, while carrying explicit speed and state-size costs.
- Keep diagonal-chunked as a throughput candidate only; its measured BPB regression needs further work before promotion.
- Keep certified-adjoint as a correctness/quality-parity path pending backward-kernel optimization; current CPU evidence does not show a speed advantage over autograd.
- These are CPU pilots (width 32–256 and at most 767,812 parameters in completed comparisons), not matched 100M-parameter pretraining. They do not establish GPU throughput, long-context language quality, production-scale behavior, or the optimal large-corpus mixture.

## 7. Main-branch state-contract acceptance

[ANC state contract CPU](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51273407662) completed successfully on main commit `41fe097dd14ac163b68bfb0d02e9feddd0bd808b`. [Foundation validation](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51273407559) also completed successfully.

Highlights from the state-contract job:
- Legacy task API: 8 tests passed.
- Explicit serial recurrence VJP: 9 forward/VJP/chunk cases passed.
- Tree-VJP acceptance: 24 cases, 12 used the certified tree path; maximum reported error was (8.81\\times10^{-13}).
- Three-seed synthetic next-byte replay: exact forward/gradient parity between serial reference and Tree path; all 32 updates used the direct Tree path per seed; streaming gradient error stayed below (4.58\\times10^{-12}).
- Sparse slot scan: empty-state, output, and gradient parity covered random, collision, and interleaved patterns through sequence length 1,024. Paired training remained numerically identical to the dense reference across 80 updates per seed.
- Low-precision sparse slot probe at length 8,193 passed its declared tolerances: FP16 output error (1.16\\times10^{-4}), BF16 output error (1.37\\times10^{-3}).

A negative result is also important: the ANC-CIM slow-integral readout candidate did not beat its parameter-matched affine readout control in the three-seed synthetic next-byte pilot. Mean final BPB was 5.244 for ANC-CIM versus 4.651 for the affine control, a 0.593 BPB disadvantage. This is a short, synthetic pilot, not a general rejection of multi-timescale memory; the current candidate should not be promoted on this evidence.

## 8. Overall research disposition

- Text-model training: chunked remains the current quality/throughput choice.
- Associative recall: RLS is a stronger specialist than StableMemory in the tested 1–16 fact sweep, with higher time and state costs.
- Certified adjoint: numerical quality parity is established in these tests; CPU training throughput remains substantially slower than autograd.
- Multi-timescale CIM readout: the current implementation loses to a matched affine control in this small synthetic pilot.
- The 100M formal ANC-Ω production pretraining milestone remains separate and is not demonstrated by these experiments.
