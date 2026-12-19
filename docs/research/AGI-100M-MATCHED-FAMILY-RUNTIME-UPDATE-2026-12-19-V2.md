# AGI-100M matched-family runtime update — 2026-12-19 (v2)

## Evidence identity

- PR #47: `research/agi-10m-1000-architecture-v2`
- Verified HEAD at report creation: `18de0b23cf0d54d0dcf23682e6979efbf2f9867f`
- Matched full-context profile run: [50438020504](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50438020504) — all four family jobs succeeded.
- Full-context AdamW optimizer run: [50438020480](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50438020480) — Transformer, SSM, and RWKV succeeded; Linear Attention was still in progress at report time.
- Architecture prototype validation run [50438020479](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50438020479) failed on the RWKV streaming equivalence smoke, not on parameter-budget compilation.

## 2048-token CPU profile

All measurements are single-thread CPU, batch size 1, context 2048. They are engineering profiles, not trained-model quality measurements.

| Family | Parameters | Forward (s) | Backward (s) | Peak RSS after backward |
|---|---:|---:|---:|---:|
| Transformer | 100,024,704 | 11.70 | 18.23 | 5.85 GB |
| Diagonal SSM | 99,999,240 | 12.83 | 26.19 | 3.96 GB |
| RWKV-inspired | 99,999,672 | 7.98 | 22.05 | 4.38 GB |
| Linear Attention | 99,971,370 | 68.35 | 193.45 | 3.00 GB |

RWKV has the fastest forward profile in this CPU run. Transformer has the shortest backward profile. Linear Attention is substantially slower in this implementation. These results do not establish a training winner because no equal-token-budget learning curves or held-out evaluations have been run.

## Full-context AdamW single-step smoke

| Family | Forward (s) | Backward (s) | AdamW step (s) | Peak RSS before optimizer step |
|---|---:|---:|---:|---:|
| Transformer | 12.06 | 18.43 | 0.306 | 5.92 GB |
| Diagonal SSM | 11.70 | 26.26 | 0.202 | 4.11 GB |
| RWKV-inspired | 7.04 | 21.57 | 0.340 | 4.37 GB |
| Linear Attention | Pending | Pending | Pending | Pending |

All three completed optimizer-step artifacts report finite gradients and finite optimizer state, and verify that a parameter changed. Each artifact explicitly records `formal_training_runs: 0`. A single synthetic AdamW step is an optimizer engineering smoke, not a pretraining run.

## RWKV prototype smoke failure and fix

The failed architecture-validation job reported `RWKV streaming or causal-prefix smoke test failed`. The compiler smoke compared full-sequence and chunked-stream outputs at absolute/relative tolerance 1e-6, while the dedicated RWKV regression test already used 2e-5 for the same chunked-state equivalence. The compiler check was stricter than the regression contract.

Commit [18de0b2](https://github.com/qingjian0/AGI-Foundatio/commit/18de0b23cf0d54d0dcf23682e6979efbf2f9867f) aligns the streaming comparison to 2e-5. The new commit triggered fresh Foundation, architecture-validation, matched-profile, and optimizer-profile workflows; at report creation they were queued/pending. The fix is committed but not yet CI-verified.

## Promotion gate

Keep all four architectures in the comparison set until at least three seeds complete the same tokenizer, corpus release, token budget, context, optimizer schedule, and held-out evaluation. Report validation bits/byte, domain scores, tokens/sec, peak memory, checkpoint recovery, and seed variance. No family is promoted by this profile alone.
