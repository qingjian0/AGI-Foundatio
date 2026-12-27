# Associative retrieval context extrapolation v2 — 2026-12-11

## Executive result

Workflow [48749640384](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640384) completed successfully and produced artifact `16508170591` (`associative-retrieval-context-extrapolation-v2`, 14,467,624 bytes).

The artifact was downloaded and inspected:
- 30 per-cell JSON reports;
- 30 model checkpoints;
- 1 aggregate `summary.json`;
- all 30 checkpoints loaded successfully with `torch.load(..., weights_only=True)`.

**No model passed the training-fit gate (0/30 cells).** Therefore the OOD scores are diagnostics only and do not demonstrate context generalization.

## Protocol

- Protocol: `associative-retrieval-shared-map-v3`.
- Five variants: recurrent A, B capacity 64, B capacity 256, B no-read, B shuffled-value.
- Three initialization seeds: 17, 29, 43.
- Two permutation seeds per initialization, giving six cells per variant and 30 total.
- Training fact counts: 2/4/8; OOD fact counts: 16/24.
- The summary reports train and OOD accuracy by query-position bucket.
- 129,600 trainable parameters per candidate; memory capacity is runtime state, not parameter count.

## Aggregate results

| Variant | Train exact | OOD 16 facts | OOD 24 facts | Mean CPU seconds/cell | Fit-gate cells |
|---|---:|---:|---:|---:|---:|
| Recurrent A | 6.25% | 2.08% | 2.08% | 45.2 | 0/6 |
| B, capacity 64 | 11.81% | 2.08% | 0.69% | 125.3 | 0/6 |
| B, capacity 256 | 8.33% | 1.04% | 3.12% | 120.5 | 0/6 |
| B, no-read | 11.11% | 2.08% | 2.78% | 43.1 | 0/6 |
| B, shuffled values | 9.03% | 3.12% | 3.82% | 128.5 | 0/6 |

## Interpretation

1. Every variant failed to fit the training set. OOD results cannot rank architecture generalization.
2. Increasing B's runtime memory capacity from 64 to 256 did not improve OOD retrieval consistently.
3. The shuffled-value condition is not worse than the learned reader. This is consistent with the earlier copy-control finding: the current task/model combination has not established correct key/value binding.
4. B's memory-enabled variants took approximately 2.7–3.0 times the CPU time of recurrent A/no-read in this run. This is a single workflow's measurement, not a hardware-independent performance claim.
5. Query-position scores remain low across early/middle/late buckets; no stable position-specific retrieval behavior is established.

## Decision

- Keep A and B as baselines only.
- Do not increase B capacity or training steps based on this result.
- Continue with the explicit KV benchmark and Candidate C design in [AGI-EXPLICIT-KV-MEMORY-RESEARCH-2026-12-11.md](AGI-EXPLICIT-KV-MEMORY-RESEARCH-2026-12-11.md).
- Require oracle-verified data, training-fit, and binding-sensitive ablations before scaling to 16/24/32 facts.

## Artifact verification

- Workflow: `48749640384`
- Artifact: `16508170591`
- Checkpoints: 30/30 weights-only loads successful.
- Reports: 30/30 JSON reports present.
- Summary: 0/30 training-fit gates passed.

No natural-language retrieval, long-context language modeling, or general reasoning claim follows from this synthetic benchmark.
