# AGI-10M 1000-Architecture Validation Protocol v1

**Status:** candidate registry created; no 10M compilation, training, or architecture promotion is claimed yet.

## 1. Objective

Screen 1,000 architecture candidates for the AGI-10M research stage. The catalog includes established architectures, explicit theoretical proposals, and original combinations. A catalog entry is a testable hypothesis, not evidence that the architecture works.

The fixed target is **10,000,000 trainable parameters ±1%**. For sparse/MoE candidates, report both total trainable parameters and active parameters per token. For external/non-parametric memory, report storage capacity separately from trainable parameters.

## 2. Existing repository evidence — preserve, do not repeat

- The earlier G1/G2 track contains 100 candidates and multi-seed experiments.
- The G3 screen covered 200 candidates at a **129,600-parameter** target, five seeds, five synthetic tasks, and 1,000 updates on CPU. This is not a 10M-scale validation and its ranking is not a general-intelligence ranking.
- The Top-30 registry and implementation census already exist. The 30 finalists passed CPU forward-shape and parameter-inventory checks. The Top-30 retrieval V1 exposed very weak answerable OOD exact match; V2 separated assignment, key-ID, prefix, unseen-value, and format shifts. The matched V2 run compared HIE-005, EPI-005, and TRA-010 over three seeds; successful aggregation is not an architecture promotion.
- F0/F1/F2 retrieval fusion has a parameter audit and software-path tests, but end-to-end training remains a separate pending gate.

Therefore, this 1,000-candidate track is a **new 10M-scale track**, not a re-labeling of earlier 129.6K results.

## 3. Candidate composition

The registry contains 1,000 deterministic candidate configurations across 25 families:
- 600 established-family candidates (15 families).
- 200 theoretical-family candidates (5 families).
- 200 original-combination candidates (5 families).

Each candidate has a stable ID, provenance class, family, factor signature, parameter target, and explicit unvalidated lifecycle status. Candidate uniqueness must be checked by canonicalized runtime factor signature, not by ID alone. Near-duplicate variants are clustered before compute is allocated.

## 4. Five-stage validation funnel

### Stage 0 — registry integrity (all 1,000)
- Validate schema, required fields, stable IDs, provenance labels, and family allocation.
- Canonicalize factor signatures; report exact duplicates and near-duplicate clusters.
- Separate literature-backed mechanisms from theory proposals and original hypotheses.
- Output: registry audit, deduplicated candidate count, and evidence ledger.

### Stage 1 — 10M implementation/parameter audit (all implementable candidates)
- Compile/instantiate each candidate using the same 10M parameter budget (±1%).
- Record exact trainable parameter count, active parameters/token, non-parametric memory, tensor shapes, FLOPs estimate, activation memory, and sequence-length complexity.
- Run forward, backward, finite-gradient, causal-mask, deterministic-seed, save/load, and batch-shape tests.
- Unimplemented theoretical candidates remain explicitly marked as specifications; they do not receive fabricated pass results.

### Stage 2 — micro-screen (up to 1,000 executable candidates)
- Use fixed synthetic mechanism tasks: associative recall, delayed recall, compositional rules, causal intervention, multi-step grid planning, selective abstention, and algorithmic generalization.
- Use matched token/update budgets and identical train/validation/test generation rules.
- Screen with a small fixed update budget; retain per-task results rather than one opaque scalar.

### Stage 3 — controlled short training (top 200)
- One common data manifest and optimizer protocol.
- Measure training stability, validation loss, OOD performance, throughput, peak memory, and energy/time where available.
- Include simple baselines and shuffled-memory / no-memory / fixed-route controls.

### Stage 4 — replicated 10M comparison (top 50)
- At least three seeds.
- Paired examples and identical data order per seed.
- Report means, standard deviations, paired confidence intervals, Pareto fronts, and task-wise failure cases.
- No candidate advances solely on synthetic benchmark performance.

### Stage 5 — deep validation (top 10)
- Expand to Chinese, English, code, mathematics, scientific reasoning, causal reasoning, planning, memory, and cross-task transfer.
- Test compositional OOD, longer context, delayed feedback, and continual-learning interference.
- Freeze evaluation manifests before final scoring.
- Promote only candidates with repeatable gains over controls and no catastrophic collapse on a core capability.

## 5. Scorecard

Use a multi-objective scorecard; retain the raw metrics:
1. Language modeling quality.
2. Exact retrieval and long-delay memory.
3. Causal intervention accuracy.
4. Compositional and algorithmic generalization.
5. Multi-step planning success.
6. Error detection and correction.
7. Cross-task transfer.
8. Training stability and sample efficiency.
9. Inference latency, throughput, and memory.
10. Parameter efficiency and implementation complexity.

Architecture rank is conditional on the task suite and compute budget. Do not describe a synthetic-screen winner as AGI or as a universal best architecture.

## 6. 10M parameter accounting

- Count all trainable tensors, including embeddings, normalization, routers, memory controllers, and output heads.
- Report tied/shared parameters once.
- For MoE, report total parameters and active parameters separately; the fixed 10M comparison uses total trainable parameters as the primary budget.
- Report external memory capacity and runtime state separately; they are not silently counted as model parameters.
- Width/depth are solved per candidate to meet the same budget, then the instantiated module inventory is audited.

## 7. Initial family inventory

Established families: Transformer, recurrent RNN/GRU/LSTM/xLSTM, SSM (S4/S5/Mamba), linear attention (RetNet/GLA/DeltaNet), convolution/Hyena, RWKV, sequence hybrids, MoE, memory-augmented networks, hierarchical memory, neural retrieval, latent world models, graph relational networks, liquid/continuous-time networks, diffusion/autoregressive hybrids.

Theoretical families: structural-causal networks, active-inference/predictive-processing networks, neuro-symbolic compositional networks, global-workspace cognitive networks, program-induction/compositional operator networks.

Original families: meta-learning controllers, active experimenters, self-modeling/self-repair networks, causal-memory-world hybrids, adaptive cognitive routers.

## 8. Research anchors

- Sieber et al., *Understanding the Differences in Foundation Models: Attention, State Space Models, and Recurrent Neural Networks*, NeurIPS 2024. Dynamical Systems Framework provides a common lens for comparing attention, SSMs, and RNNs: https://papers.nips.cc/paper_files/paper/2024/file/f271a36160097fbdb06a9adeb1605343-Paper-Conference.pdf
- Mamba: https://arxiv.org/abs/2312.00752
- Mamba-2 / State Space Duality: https://arxiv.org/abs/2405.21060
- RetNet: https://arxiv.org/abs/2307.08621
- RWKV: https://arxiv.org/abs/2305.13048
- xLSTM: https://arxiv.org/abs/2405.04517
- Hyena: https://arxiv.org/abs/2302.10866
- JEPA: https://arxiv.org/abs/2301.08243
- DreamerV3: https://arxiv.org/abs/2301.04104
- Neural Turing Machines: https://arxiv.org/abs/1410.5401
- Mixture-of-Experts: https://arxiv.org/abs/1701.06538

## 9. Immediate next action

Run Stage 0 against `experiments/architecture-search/agi-10m-1000-registry-v1.json`; then implement Stage 1 adapters for the existing compiler families. The first measurable deliverable is not a winner: it is the exact count of unique, executable, parameter-matched 10M candidates and the list of theoretical candidates that still need implementation.
