# A-Expanded routing and initialization diagnostics — 2026-12-09

## Setup

- Architecture: A-Expanded V0, exactly 129,600,000 trainable parameters.
- Router: 10-way state-conditioned top-1, straight-through softmax gate.
- Diagnostic batch: 4 sequences × 128 byte steps = 512 routed tokens per run.
- Seeds: 17, 29, 43.
- Each initialization scale was evaluated for each seed: zero, 1e-4, 1e-3.
- Function preservation was measured against a standalone A Core initialized from the exact same core state.

## Zero-output initialization

| Seed | Top-1 expert counts | Dead experts | Max expert load | Relative logit delta | Relative state delta |
|---|---|---:|---:|---:|---:|
| 17 | [68,38,21,215,0,49,3,12,42,64] | 1 | 41.99% | 0 | 0 |
| 29 | [73,36,95,83,18,40,60,51,53,3] | 0 | 18.55% | 0 | 0 |
| 43 | [59,36,30,47,98,18,24,53,48,99] | 0 | 19.34% | 0 | 0 |

The initial function exactly matches A Core in all three seeds. The routing snapshot is seed-sensitive: seed 17 is imbalanced, while seeds 29 and 43 are more even. These 512-token snapshots do not establish persistent expert collapse.

## Gradient cold-start

For zero output-projection initialization:
- Step 1 router gradient norm is exactly 0; all 3,600 router entries have zero gradient in all three seeds.
- Step 1 expert output-projection ("up") gradients are nonzero for routed experts; expert down-projection gradients are zero because the output projection is zero.
- After one SGD update, step 2 router gradient becomes nonzero in all 3,600 entries in all three seeds.
- Step 2 router gradient norms: seed 17 = 5.1120e-4; seed 29 = 1.3469e-1; seed 43 = 1.3743e-3.

This is a one-update gradient cold-start, not a permanently disconnected router. The scale variation across seeds means the next experiment should log router update magnitudes and routing entropy across actual training, not infer convergence from a two-step diagnostic.

## Nonzero output-projection initialization

| Seed | std | Relative logit delta | Relative state delta | Max expert load |
|---|---:|---:|---:|---:|
| 17 | 1e-4 | 12.20% | 49.21% | 30.08% |
| 29 | 1e-4 | 7.24% | 23.42% | 25.78% |
| 43 | 1e-4 | 4.55% | 10.48% | 26.56% |
| 17 | 1e-3 | 35.86% | 101.60% | 31.45% |
| 29 | 1e-3 | 48.57% | 120.62% | 26.17% |
| 43 | 1e-3 | 35.29% | 101.24% | 24.61% |

Nonzero initialization changes the routing snapshot and allows earlier gradient flow, but breaks the defining initial-function equivalence. It is rejected as a drop-in replacement for zero initialization.

## Decision and next experiment

Keep zero initialization in the main A-Expanded candidate. Run a matched task-training comparison with:
1. zero-init A-Expanded baseline;
2. a function-preserving router warm-up schedule (router updates begin after the first expert output-projection update);
3. zero-init plus an explicitly measured load-balancing objective.

Record per-step loss, router gradient norm, expert selection counts, dead-expert fraction, entropy, update norm, actual FLOPs, peak memory, throughput and task-level validation/OOD metrics. Compare at both equal optimizer-update and measured-compute budgets.

No capability or leaderboard claim follows from these diagnostics.
