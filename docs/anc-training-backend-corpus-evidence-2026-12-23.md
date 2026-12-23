# ANC training backend and corpus evidence — 2026-12-23

## Provenance

- Experiment source commit: `499fdd6b72f6af3dcad2d61be4bfcc56e11d5d67`.
- The later integration ancestry-sync commit `f6d1e4442dc50c995652799b9ebdbbe8837f140f` has the same Git tree as the experiment source commit.
- Runtime: GitHub-hosted Ubuntu CPU runners, Python 3.12, PyTorch 2.6.0+cpu, one OMP/MKL thread.
- Validation metric: lower `validation_final_bits_per_byte` (BPB) is better.
- Throughput is the harness-reported training bytes per second; it is CPU- and workload-specific.

Runs:
- [ANC ridge real-text pilot](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940539) — 6/6 matrix jobs succeeded.
- [ANC corpus-budget scaling](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940498) — 6/6 matrix jobs succeeded.
- [ANC RLS unit regression](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940503) — 72 tests passed.
- [ANC finite-horizon certificate](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940593) — job succeeded.

## 1. Matched memory-backend comparison

Design:
- Seeds: 17, 29, 43.
- Widths: 32 and 64; 2 layers; group dimension 8; memory dimension 8.
- Context length 64; batch 2; 1,000 optimizer steps; 128,000 training tokens per run.
- Five backends compared at matched parameter count: serial, chunked, RLS, diagonal, diagonal-chunked.
- Every row used the same pinned training text hash and the same held-out evaluation hash within its seed/width cell.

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
- For this language-model training objective and tested budget, chunked is the best quality/throughput trade-off among the five candidates. RLS remains a retrieval-specific candidate; these results do not rule out a benefit on associative-recall tasks.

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

## 3. Mathematical, state, and replay checks

The finite-horizon workflow on the experiment source commit completed successfully:
- 163 passed in the error-bound, finite-horizon, affine-scan, matrix-scan, block-scan, and Newton-local-certificate group.
- The chunked/stable-memory/replay group completed with a clean 100% pytest result.
- 170 passed in the Tree VJP, shared-query, and RLS group.
- Exact checkpoint replay passed for serial, chunked, RLS, diagonal, and diagonal-chunked.
- The matched-budget unified competition evidence check passed.

The dedicated RLS unit workflow also passed all 72 tests on the review branch and again on the integration branch.

## 4. Promotion decisions and limits

- Keep chunked as the preferred default memory backend for the tested text-model training configuration.
- Keep RLS available for dedicated retrieval/associative-recall competitions rather than selecting it as the default language-model memory backend on the basis of the current results.
- Keep diagonal-chunked as a throughput candidate only; its measured BPB regression needs further work before promotion.
- These are small CPU pilots (width 32–128 in the completed comparisons), not a matched 100M-parameter pretraining result. They do not establish GPU throughput, long-context quality, or production-scale behavior.

## 5. Remaining live experiments at record time

- [ANC RLS architecture competition](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940549) — still running; no result recorded here.
- [ANC frontier scaling](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51272940565) — still running; partial jobs are not used for a final ranking.
- Main-branch full validation and ANC state-contract checks are separate from these CPU pilot conclusions.
