# Cognitive task diagnostics — 2026-12-11

## Status

Workflow [Run 48749640364](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640364) completed all listed jobs except the nested memorization-curve job at the time this report was prepared. The run remains in progress; this report records only artifacts already uploaded and inspected.

## 1. Five-seed delayed-retrieval pilot

- Artifact: `16503092509` (`cognitive-task-v0-five-seed-pilot`)
- SHA-256: `c5b5ddc8341152e0c35558eb50f5c3a937b65ac061ba5cc6b9ce867284ddb762`
- 5 seeds (17, 29, 43, 71, 101) per candidate; 8 train and 8 OOD examples per cell.
- All 10 candidate/seed cells had 0/8 train Exact Match and 0/8 OOD Exact Match.

| Candidate | Train Exact Match | OOD Exact Match | Mean train byte accuracy | Mean OOD byte accuracy |
|---|---:|---:|---:|---:|
| A | 0% | 0% | 11.07% | 4.64% |
| B | 0% | 0% | 13.57% | 7.50% |

This pilot provides no evidence that either model learned delayed retrieval.

## 2. Staged retrieval curriculum

- Artifact: `16503397466` (`staged-retrieval-curriculum`)
- SHA-256: `fe2656c51565eb95db064f0ac410c02f3d9fe82ad877201d48c58753934e7bdc`
- 4 stages × 2 candidates × 3 seeds = 24 cells.
- Every cell had 0% train and 0% OOD Exact Match.

| Stage | Candidate A train byte accuracy | A OOD | Candidate B train byte accuracy | B OOD |
|---|---:|---:|---:|---:|
| 0 | 24.40% | 5.36% | 13.10% | 7.74% |
| 1 | 23.81% | 16.07% | 13.69% | 7.14% |
| 2 | 14.29% | 6.55% | 8.33% | 5.95% |
| 3 | 15.48% | 7.74% | 16.07% | 7.14% |

The stages show no exact retrieval. Byte accuracy alone is not a pass criterion.

## 3. Single-example long-context probes

- Candidate A artifact: `16501563741`, SHA-256 `4c38f2c29b2ef75d2295b66200cc7b9efb359bbe2843176c9585809cc2ba138b`.
- Candidate B artifact: `16501234990`, SHA-256 `4afb09ac119d4a698215d3e731a5367c0e7fc574c6b3500ad37755e4801d69fa`.
- Seed 17; one train and one OOD example per candidate.

| Candidate | Train Exact Match | OOD Exact Match | Train teacher-forced byte accuracy | OOD byte accuracy |
|---|---:|---:|---:|---:|
| A | 0% | 0% | 28.57% | 0% |
| B | 0% | 0% | 85.71% | 28.57% |

Candidate B predicted six of seven training target bytes correctly under teacher forcing but still failed full autoregressive Exact Match. This points to a remaining byte-level completion error; it does not count as a successful one-example overfit.

## 4. Interpretation

- The five-seed delayed-retrieval pilot and 24-cell staged curriculum both fail the exact-match gate.
- The single-example B probe approaches teacher-forced fitting but does not produce the exact completion.
- Separate optimization-sanity jobs passed, but decreasing a scalar loss on a tiny fixed example is not equivalent to exact autoregressive retrieval.
- The symbolic oracle is a benchmark correctness control, not a learned-model result.
- The nested memorization curve is still running and is intentionally not reported here.

## 5. Next decision gate

Use the memorization-curve artifact to identify the largest example count that the current training path can exactly overfit. If one example cannot reach autoregressive Exact Match, debug target alignment, stop-token behavior, and generation before increasing retrieval-task complexity or training steps. Only after a reliable exact-fit control should OOD retrieval results be used to compare architectures.
