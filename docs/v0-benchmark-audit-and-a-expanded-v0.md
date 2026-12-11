# V0 Benchmark Audit and V1 Corrections

**Scope:** static audit of the task generator and training/evaluation code on the task-experiments branch. This is a design review, not a new model-performance result.

## Findings that affect interpretation

1. **Validation split added after the original V0 pilot.** The original harness built train and OOD only. The current trainer now builds a separate deterministic validation split with disjoint prompts and key/entity namespaces, while keeping OOD untouched. Earlier V0 results remain based on the old two-way protocol and should not be retroactively relabeled.
2. **Grid planning is not obstacle planning.** The current grid task has no obstacles and emits a fixed horizontal-then-vertical shortest path. The OOD shift changes the grid dimensions, not obstacle topology or action constraints.
3. **Compositional rules use one training expression.** Training examples instantiate `AND(OR(A,B),C)` while OOD uses `XOR(AND(A,B),C)`. This tests transfer to a different expression under a narrow grammar, not broad rule induction across varied training compositions.
4. **Causal task has a deliberate intervention shift.** Training always asks `do(X=1)`; OOD uses `do(X=1-X_observed)`, including `do(X=0)`. Report this as intervention-value generalization under a supplied SCM, not causal discovery.
5. **Delayed retrieval is a copying and context-retention probe.** Keys and values are generated synthetically. The OOD key namespace changes, and distractors can be shuffled. This does not test natural-language memory or semantic retrieval.
6. **Candidate B's default memory can truncate prompts.** Its FIFO stores at most 128 hidden states, while retrieval prompts can exceed that length. A capacity-256 control is useful, but memory capacity must be reported as runtime state, not trainable parameters.
7. **Stop diagnostics must observe the stop token.** Inferring newline termination from decoded output length is fragile. The trainer now records whether the newline byte was actually selected; capped generations count as non-terminated.
8. **The benchmark's target-only teacher-forcing loss and greedy exact-match are different measurements.** Low teacher-forced loss does not guarantee exact-match generation. Keep both, alongside per-task diagnostics.

## V1 benchmark requirements

- [x] Add a deterministic validation split generated from disjoint seeds and entity/key namespaces; do not tune on OOD.
- Add obstacle maps with reachable and unreachable goals, varied start/goal positions, and path verification by a separate reference solver.
- Vary Boolean expressions and rule families within training, then hold out compositions/operators systematically. Include train-distribution and compositional OOD partitions.
- Separate causal prediction, intervention generalization, hidden-variable inference, and mechanism-shift tasks. Include cases where observational data are non-identifying and the correct response is uncertainty or a request for intervention.
- Sweep retrieval length, distractor count, fact position, and memory capacity; include controls for prompts shorter than the memory window.
- Report exact-match, target loss, first-byte accuracy, actual newline-stop rate, truncation rate, generated length, per-task results, and multi-seed uncertainty.
- Preserve task generator versions and serialized examples so results can be reproduced exactly.

## A-Expanded V0 architecture contract

The first executable A-Expanded hypothesis uses the original A Core plus a state-routed sparse expert bank:

- A Core: 129,600 parameters.
- Router: 10 × 360 = 3,600 parameters.
- Nine experts of width 17,982 and one expert of width 17,977.
- Each expert has bias-free matrices [width, 360] and [360, width].
- Expert total: 129,466,800 parameters.
- Added total: 129,470,400 parameters.
- A-Expanded total: exactly 129,600,000 parameters.

The router selects one expert per token using top-1 routing with a straight-through softmax gate. Only the selected expert is evaluated for that token. Expert output matrices are zero-initialized, so the initial A-Expanded function should match the A Core exactly; the expansion can then learn residual corrections. This creates a falsifiable sparse-expansion baseline, not a claim that ten experts correspond to ten cognitive faculties.

The model manifest reports total and component counts. Tests must verify exact count, initial function equivalence, finite active-expert gradients, and checkpoint compatibility before any long training. Compute cost, active parameters, memory, throughput, and wall time must be reported separately from total parameter count.

## Required next experiments

1. Run A Core and A-Expanded on a one-byte optimization sanity task to verify the expanded path can learn.
2. Run short retrieval examples below and above B's memory capacity; compare capacities 128 and 256.
3. Compare A Core and A-Expanded on the same small task, seeds, data, and optimizer steps before launching expensive multi-seed runs.
4. Only then run a controlled multi-seed experiment with validation-based model selection and untouched OOD evaluation.

## First A-Expanded route/gradient diagnostic (2026-12-09)

The new `scripts/diagnose_a_expanded.py` runs a deterministic 16-token CPU trace and two consecutive backward passes, with one SGD update between them. CI run 48312142557 passed the diagnostics job; the corresponding validation run 48312149877 passed 57 tests and Ruff.

Observed on seed 17:

- Top-1 expert token counts: `[4, 0, 5, 0, 0, 1, 0, 2, 0, 4]`; five experts received no tokens in this short trace.
- Maximum top-1 load share: 31.25%.
- Mean normalized softmax router entropy: 0.99917. This is not contradictory: softmax probabilities are high-entropy while argmax decisions still leave five experts unused in a 16-token sample.
- Mean unique active parameter set for the observed routed tokens: 13,079,340 per token (10.092% of 129.6M total).
- First backward: router gradient norm exactly 0; active experts' down-projection gradients are zero, while several active up-projections receive nonzero gradients.
- After one SGD update: router gradient norm becomes 2.2065e-8 with all 3,600 entries nonzero; active experts' down-projection gradients also become nonzero.

This confirms the expected first-step gradient bottleneck caused by zero-initialized expert output projections. It does not establish persistent expert starvation or routing collapse: the trace contains only 16 tokens and one seed. Required follow-up is longer multi-seed traces, optimizer-step/update counts per expert, and controlled initialization/auxiliary-load-balance ablations.

Diagnostic artifact: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48312142557/artifacts/16290251276

## Three-seed, 512-token A-Expanded routing pilot

The expanded CI diagnostic completed on seeds 17, 29 and 43, each with batch size 4 and sequence length 128 (512 routed tokens per seed). All three diagnostics and the validation suite passed.

| Seed | Top-1 counts (experts 0–9) | Dead experts | Max load share | Normalized softmax entropy | Step-2 router grad norm |
|---|---|---:|---:|---:|---:|
| 17 | `[68,38,21,215,0,49,3,12,42,64]` | 1 | 41.99% | 0.9730 | 4.826e-4 |
| 29 | `[73,36,95,83,18,40,60,51,53,3]` | 0 | 18.55% | 0.9621 | 1.347e-1 |
| 43 | `[59,36,30,47,98,18,24,53,48,99]` | 0 | 19.34% | 0.9710 | 1.374e-3 |

Across all three seeds, first-backward router gradient norm remained exactly zero. After one SGD update, the router gradient became nonzero in all 3,600 entries for every seed. Mean normalized router entropy was about 0.9687; mean maximum top-1 load share was about 26.63%. Average unique active parameter fraction remained about 10.09%.

Interpretation: the 16-token pilot's five unused experts were a sample-size artifact, not a stable pattern across 512-token traces. However, load is seed-sensitive: seed 17 routes 41.99% of tokens to expert 3 and leaves expert 4 unused, while seeds 29 and 43 are substantially more balanced. The zero-initialization first-step gradient bottleneck is reproducible across all three seeds. The next experiment should isolate whether a small nonzero output initialization, staged router unfreezing, or an auxiliary load-balancing term improves early gradient flow and seed-to-seed load variance without degrading the A Core starting function.

Artifacts (each contains the JSON report):
- Seed 17: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48312658192/artifacts/16290487014
- Seed 29: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48312658192/artifacts/16291526701
- Seed 43: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48312658192/artifacts/16290186940
