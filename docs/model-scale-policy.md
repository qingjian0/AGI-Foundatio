# A Core and Expansion Research Policy

> 来自 [PR #7](https://github.com/qingjian0/AGI-Foundatio/pull/7) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

**User's intended direction:** preserve the original 129,600-parameter A as the AGI core foundation, then derive a 129,600,000-parameter (1.296 亿) expanded model from it.

This document records the intended research direction. It does not claim that A is already a validated AGI core or that the expanded architecture has been implemented.

## 1. Canonical parameter tiers

| Tier | Exact unique trainable parameters | Meaning |
|---|---:|---|
| A Core | 129,600 | Original A core prototype and its core computational mechanism |
| A-Expanded | 129,600,000 | A-derived expanded model; exactly 1,000 times the A Core total |
| Large-scale successor | 1,000,000,000 | A possible later tier, justified only by measured bottlenecks |

Decimal unit conversion:
- 129,600 = 12.96 万.
- 129,600,000 = 1.296 亿 = 129.6M = 0.1296B.
- 1,000,000,000 = 10 亿 = 1B.
- 1.296 亿 is not exactly 0.1B (1 亿); do not conflate the two.

For the A-Expanded target:
- retained A-core budget: 129,600;
- additional expansion budget: 129,470,400;
- total: 129,600,000.

All counts mean unique trainable model scalars. Optimizer state, gradients, activations, runtime memory, and frozen external assets are reported separately.

## 2. What A currently is

The current Candidate A implementation has:
- E: 256 × 360 = 92,160 parameters, tied between byte input embedding and output projection;
- B: 52 × 360 = 18,720 parameters;
- A: 360 × 52 = 18,720 parameters;
- total: exactly 129,600.

Its recurrent update is:

\[
h_{t+1}=\tanh(E[x_t]+h_t+(h_tB^T)A^T).
\]

This is an executable low-rank recurrent byte-model hypothesis. It currently has no separate learned long-term memory, object-binding system, causal world model, planner, or modality-specific perception stack. These functions must be designed and tested; they cannot be assumed to emerge merely because the parameter budget grows.

Candidate B remains a same-budget research comparator. It is not a replacement for the user's A-core direction.

## 3. Expansion hypotheses to compare

Do not commit to a single expansion topology before testing these alternatives:

### H1 — Core-preserving peripheral modules
Keep A's core transition as a stable, identifiable path. Add trainable modules for memory, retrieval, relational/object binding, causal/world modeling, planning, language processing, and modality interfaces. Specify how each module reads from and writes to the shared state, and how it is trained.

### H2 — A-derived specialized recurrent experts
Use A-shaped or A-derived recurrent units as independently trainable specialists. Add a router or deterministic dispatch mechanism and test sparse activation. Account for router parameters, expert parameters, load balancing, communication, and active parameters. Simple replication is only a control: duplicated units do not automatically become useful specialists.

### H3 — Hierarchical and multi-timescale A
Retain a shared A-like transition while adding distinct fast, working, episodic, and slow/consolidated state paths, plus controlled recurrent computation depth. Test stability, interference, credit assignment, and long-horizon retrieval.

### H4 — Hybrid expansion
Combine a preserved A core with a small number of specialized recurrent experts and hierarchical memory/planning paths. This is a promising hypothesis, not a selected architecture.

## 4. Core-preservation semantics are an open decision

Compare at least these variants:
1. **Frozen anchor:** original A parameters remain unchanged; expansion learns around them. Strong preservation, but the core cannot adapt.
2. **Jointly trainable core:** initialize from A and allow continued updates. More flexible, but may cause catastrophic drift; retain checkpoint/regularization controls.
3. **Anchor plus adaptive copy:** keep a frozen A reference and a trainable A-derived copy. Supports comparison and adaptation, but uses extra parameters and may duplicate computation.
4. **Shared core with specialized adapters/experts:** retain one shared A mechanism and add separately counted trainable specializations.

Measure function preservation on a fixed probe suite before and after expansion, as well as downstream capability. Do not use parameter-name similarity as evidence that the original computation was preserved.

## 5. Parameter accounting and allocation

The A-Expanded registry must sum exactly to 129,600,000 unique trainable scalars. Start with a component budget proposal, but treat it as a hypothesis and revise it using evidence. Every embedding, bias, normalization term, gate, router, adapter, memory projection, modality encoder, and prediction head counts.

Publish:
- core tensors and whether they are frozen/shared/copied/trainable;
- added modules and tensor-level shapes;
- unique and active parameters;
- actual storage-sharing checks;
- forward-path and gradient coverage;
- FLOPs, activation/cache memory, throughput, and hardware;
- training data, compute, seeds, and checkpoint lineage.

Do not count a tied tensor twice. Do not hide external pretrained models or learned tokenizers outside the registry.

## 6. Research and promotion gates

### A Core gate
- Verify exact 129,600 parameter count and gradients.
- Establish reproducible training and evaluation.
- Measure sequence learning, memory, compositional generalization, causal intervention, planning, calibration, and OOD behavior.
- Compare with parameter-matched recurrent, GRU, MLP, symbolic, and memory baselines.
- Establish known strengths and failure modes; passing implementation tests is not capability proof.

### A-Expanded gate
- Start from a documented A checkpoint or explicitly state that only the architecture, not learned knowledge, is inherited.
- Test frozen-anchor, joint-training, copy, and adapter/expert variants.
- Use matched data and compute controls to separate parameter-count gains from more data, training steps, and inference compute.
- Run component ablations and multiple seeds.
- Demonstrate that the expanded model retains core probe behavior and improves held-out tasks, rather than merely increasing training-set fit.
- Test long-horizon memory, multi-step reasoning, causal/world-model adaptation, planning, cross-domain transfer, and continual learning.

### 1B successor gate
Only consider 1B after A-Expanded identifies measured bottlenecks that additional capacity can plausibly solve. A 1B model should be an evidence-based descendant, not a blind 10× enlargement.

## 7. Immediate next experiments

1. Freeze the A Core source and a deterministic checkpoint/probe protocol as the reference baseline.
2. Audit and reproduce current A results before any expansion.
3. Implement small-scale H1/H2/H3 prototypes under matched compute and parameter budgets.
4. Compare core-preservation variants on the same held-out probe suite.
5. Select the best-supported topology, then produce a tensor-level 129.6M parameter allocation.
6. Build and maintain the A-Expanded parameter registry and automated exact-count test; the first sparse-expert prototype and exact-count test now exist on PR #3's `research/task-experiments-v0` branch. Validate its one-step training smoke before larger runs.

## 8. Evidence and non-claims

- 129,600 is the user's intended foundational A budget; this is a design decision, not evidence that this parameterization is an optimal or sufficient AGI core.
- 129.6M is the intended A-derived expansion target. A first sparse-expert implementation exists on PR #3's `research/task-experiments-v0` branch and its initial core-preservation/gradient tests passed CI on commit `692313c`, and a one-step A-Expanded training smoke passed on commit `aaa1a9d` (one step only; OOD exact-match 0.0). A paired A Core/A-Expanded one-step orchestration smoke passed CI on commit `8385dc3` (one seed/one step; both train and OOD exact-match 0.0, so this is plumbing validation only); the model is not yet substantively trained or evaluated for generalization.
- A parameter count alone proves neither capability nor general intelligence.
- Any result must distinguish runnable code, passing tests, trained checkpoint, measured task performance, OOD transfer, and independent capability validation. The current task harness has separate train/validation/OOD splits; historical two-way V0 results remain labeled according to their original protocol.
