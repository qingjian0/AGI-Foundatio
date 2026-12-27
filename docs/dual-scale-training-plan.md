# Dual-Scale A Training Program

> 来自 [PR #7](https://github.com/qingjian0/AGI-Foundatio/pull/7) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

**Status:** research specification; implementation and experiments are pending unless separately recorded with exact commit and run artifacts.

## 1. Objective

Develop and evaluate two related model scales together:

- **A Core:** exactly 129,600 trainable parameters.
- **A-Expanded:** exactly 129,600,000 trainable parameters (1.296 亿), derived from and preserving A Core.

The two models share a research program, task definitions, data provenance rules, evaluation splits, and reporting format. They are not competing project directions and neither is presumed capable of AGI.

## 2. Parameter contract

| Item | Trainable parameters |
|---|---:|
| A Core | 129,600 |
| Expansion increment | 129,470,400 |
| A-Expanded total | 129,600,000 |
| Scale ratio | 1,000x |

A-Expanded must include the original A Core tensors as an identifiable, auditable submodule or provide an explicit mathematically equivalent preservation mapping. Its parameter manifest must count unique trainable tensors exactly once, disclose tied/shared tensors, and fail construction if the total differs from 129,600,000.

Candidate B remains a parameter-matched comparator at 129,600 parameters; it is not a replacement for A Core. Any runtime memory, cache, optimizer state, retrieval index, or external tool state must be reported separately from trainable parameter count.

## 3. Parallel workstreams

### Workstream A — A Core mechanism and training research

1. Reproduce the existing A Core baseline from a pinned commit.
2. Diagnose optimization before changing architecture: loss curves, gradient norms, recurrent-state norms, tanh saturation, activation statistics, and finite-value checks.
3. Re-run recurrent-gain and initialization experiments across multiple seeds and examples, not only single-example fitting.
4. Add controlled probes for delayed retrieval, compositional rule induction, hidden-variable causal inference, counterfactual prediction, obstacle planning, mechanism shifts, and error correction.
5. Test OOD generalization and interference explicitly. Report per-task results and uncertainty, not only aggregate exact match.
6. Preserve the exact 129,600-parameter budget for the primary A Core line. Treat architecture changes as named ablations with manifests.

### Workstream B — A-Expanded architecture and scale research

1. Define an expansion architecture that retains A Core as the root computation and allocates exactly 129,470,400 additional trainable parameters.
2. Publish a layer-by-layer parameter manifest before training.
3. Keep the first expansion implementation modular: A Core, expansion blocks, and explicit interfaces between them.
4. Compare at least two initialization strategies: core-preserving initialization and a separately identified expansion initialization. Do not silently overwrite or reshape the original A Core weights.
5. Validate forward shapes, gradients, parameter counts, checkpoint round trips, and deterministic small-batch overfit before large runs.
6. Train only after the architecture passes the contract tests. Report memory use, throughput, tokens, optimizer steps, wall time, and hardware.

The expanded architecture is a hypothesis until implemented and tested. A first executable sparse-expert A-Expanded V0 prototype now exists on PR #3 branch `research/task-experiments-v0` (source commit `5b2277d`; current branch head at this update is tracked separately). Its manifest is designed to total exactly 129,600,000 parameters and its tests verify initial A Core function preservation and active-expert gradient flow. The tests and Ruff validation passed on commit `692313c`. The one-step A-Expanded training smoke passed in CI run `48054680497` at commit `aaa1a9d`: it completed one optimizer step with 129,600,000 trainable parameters, loss 5.5154 nats/target byte, and OOD exact-match 0.0. This verifies the training path executes, not that it learned or generalized. A paired A Core/A-Expanded one-step orchestration smoke passed in CI run `48054968414` at commit `8385dc3`. Both models executed the same five-task synthetic protocol with one seed and one optimizer step; both train and OOD exact-match were 0.0. This confirms the paired runner and 1000x parameter-ratio check execute, not that either model learned. The 1.296 亿 parameter count alone is not evidence of improved reasoning or generality.

## 4. Shared training and evaluation contract

Both scales should use the same versioned task generators, corpus provenance and licensing rules, train/validation/OOD split definitions, target-only loss conventions where applicable, and metric implementations.

Run two distinct comparison regimes:

- **Data/step-matched:** same training examples or tokens and optimizer-step budget. This measures how scale behaves under the same exposure.
- **Compute-matched:** comparable measured training compute or a clearly stated compute proxy. This measures capability per unit compute.

Do not conflate these regimes. For each run record model/config hash, source commit, seed, dataset version, token count, optimizer, learning-rate schedule, batch size, steps, elapsed time, peak memory, hardware/software versions, checkpoint hash, and evaluation outputs.

Required metrics include training and validation loss, exact match where appropriate, task-specific success, calibration or uncertainty where meaningful, OOD performance, robustness to distractors/interference, and performance by context length or planning horizon. Include confidence intervals across seeds for headline comparisons.

## 5. Training stages and gates

### Gate 0 — Reproducibility

- Pin source commit and environment.
- Verify exact parameter manifests for A Core and Candidate B.
- Reproduce existing baseline and retain raw logs.
- Confirm data splits and seed handling are deterministic.

### Gate 1 — A Core learning diagnostics

- Establish whether optimization is stable across multiple examples and seeds.
- Locate saturation, gradient-flow, state-retention, and generation failure modes.
- Require learning beyond one-example memorization and measure OOD separately.
- Do not select an architecture winner from a single seed or one synthetic task.

### Gate 2 — A-Expanded contract and smoke tests

- Implement exact 129,600,000 parameter accounting.
- Verify preservation of A Core tensors and expansion interfaces.
- Pass forward/backward finite checks, checkpoint round trips, and small-batch overfit.
- Publish the architecture and initialization manifests before a full training run.

### Gate 3 — Paired training

- Train A Core and A-Expanded against the shared task suite.
- Run data/step-matched and compute-matched comparisons.
- Include multiple seeds and task-level diagnostics.
- Keep Candidate B as a bounded comparator where it answers a specific memory/architecture question.

### Gate 4 — Generalization and robustness

- Evaluate held-out compositions, changed mechanisms, longer horizons, distractors, counterfactuals, and task mixtures.
- Test continual-learning interference and recovery after errors.
- Require replication before promoting a result to a capability claim.

## 6. Current evidence and limitations

Existing repository work reports a negative five-seed V0 pilot with zero train and OOD exact-match across its tested tasks, alongside narrow one-example optimization results that do not transfer OOD. Recurrent-gain sensitivity and hidden-state saturation have been identified as mechanisms to investigate. These findings motivate diagnostics; they do not prove either model family is incapable. The current trainer now builds deterministic, prompt-disjoint train/validation/OOD splits and reports all three separately; the original five-seed V0 pilot predates that three-way protocol.

The existing A Core is a low-rank recurrent byte-model prototype. It does not yet constitute a complete AGI system. A-Expanded now has an implemented sparse top-1 expert prototype and a parameter-count/core-preservation test on PR #3's branch; its one-step training smoke is queued for CI validation, while substantive training, multi-seed evaluation, and OOD comparison remain pending.

## 7. Reporting rules

Every result must be labeled as one of:

- **Specified:** written design or protocol only.
- **Implemented:** code exists at a pinned commit.
- **Smoke-tested:** narrow execution validates basic mechanics.
- **Experimentally evaluated:** complete run artifacts and metrics exist.
- **Replicated:** independent seeds or runs reproduce the result.
- **Capability evidence:** robust, held-out performance supports a narrowly stated capability claim.

Never describe a planned, implemented, or smoke-tested component as trained, generalized, autonomous, or AGI without corresponding evidence.
