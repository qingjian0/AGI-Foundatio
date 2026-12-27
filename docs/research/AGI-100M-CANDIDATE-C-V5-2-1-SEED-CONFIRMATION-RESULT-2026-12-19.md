# Candidate C v5.2.1 — 2026-12-19 seed-confirmation result

## Run provenance

- Repository: `qingjian0/AGI-Foundatio`
- PR: #30
- Workflow: Candidate C v5.2 compositional-key validation
- Run: [50455263165](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455263165)
- Aggregate artifact: `explicit-kv-v5-2-1-aggregate` (artifact ID `17302867425`)
- Protocol: 129,600 trainable parameters; 400-update new-seed confirmation; targeted update curves at 400/600/800 updates.
- All 30 workflow jobs completed successfully. The aggregate experiment status is `failed` because the frozen quality gates were not met; this is a metric-gate failure, not a failed training job.

## New-seed confirmation

The aggregate contains 44 expected cells, including 20 new-seed confirmation cells. 17/20 new-seed cells passed all gates. Three cells failed only the 64-fact OOD exact-match gate:

| Model seed | Data seed | Failed gate |
|---:|---:|---|
| 127 | 20261224 | 64-fact OOD exact match >= 90% |
| 173 | 20261224 | 64-fact OOD exact match >= 90% |
| 197 | 20261225 | 64-fact OOD exact match >= 90% |

All other recorded gates passed for these cells: train fit, parameter budget, split disjointness, 4/8/16/32-fact OOD thresholds, query subgroups, and control margin.

## OOD exact-match by fact count

Map-clustered estimates across eight clusters:

| Facts | Mean exact match | 95% interval |
|---:|---:|---:|
| 4 | 100.000% | [100.000%, 100.000%] |
| 8 | 99.844% | [99.531%, 100.000%] |
| 16 | 99.453% | [98.984%, 99.844%] |
| 32 | 98.750% | [98.242%, 99.219%] |
| 64 | 93.398% | [92.227%, 94.375%] |

The 64-fact mean remains above 90%, but the cell-level gate is not met consistently. Aggregate means do not override failed per-cell gates.

## Targeted update curves

Five of eight targeted curves recovered all gates by 600 or 800 updates. Three did not:

| Cell | OOD exact at 400 | at 600 | at 800 | Outcome |
|---|---:|---:|---:|---|
| 29:20261221 | 93.95% | 95.56% | 96.37% | Recovered at 600 |
| 101:20261221 | 91.13% | 92.54% | 93.55% | Not recovered |
| 113:20261222 | 94.56% | 94.96% | 95.36% | Not recovered; 4/8/16/32 gate still failed |
| 127:20261221 | 93.35% | 95.36% | 95.97% | Recovered at 600 |
| 149:20261221 | 94.15% | 94.96% | 95.56% | Recovered by 600 |
| 149:20261222 | 94.35% | 94.96% | 95.36% | Recovered by 600 |
| 149:20261223 | 94.35% | 95.56% | 95.77% | Recovered at 600 |
| 173:20261221 | 91.13% | 92.14% | 92.14% | Not recovered |

## Decision

- Keep Candidate C v5.2.1 **not promoted**.
- Do not treat the 17/20 pass rate or the aggregate 64-fact mean as a release pass.
- Preserve the three 64-fact seed failures and the three unrecovered update curves as explicit follow-up targets.
- Any next experiment must retain the same per-cell gates and report the full seed-level distribution; do not pool these results with older protocols.

## Interpretation boundary

This is a synthetic byte-level associative-retrieval benchmark. It is not evidence of natural-language reasoning, broad transfer, or AGI capability.
