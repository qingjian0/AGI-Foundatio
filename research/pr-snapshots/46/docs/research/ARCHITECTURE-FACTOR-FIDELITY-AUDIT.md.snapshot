# Architecture factor fidelity audit

Date: 2026-12-10  
Audited branch: `research/architecture-search-100`  
Runtime implementation baseline: `1eeae9e8e6308081a1ff5f8e34b62654d05a9ea7`  
Latest verification commit: `3794e379103e20423b05890ae557ae32d12da65e`

## Why this audit exists

G0 verifies candidate graph compilation, formula-to-module parameter counts, forward passes, and gradient presence. Those checks alone do not prove that every declared architecture factor changes runtime behavior. The initial G1/G2 runs exposed several factors that were declared in blueprints but not consumed by module construction.

The gaps below have now been wired into runtime modules and covered by factor-effect tests. The pre-fix G2 report remains a baseline and must not be treated as the final factor-level ranking.

## Factor coverage matrix

| Family | Runtime implementation now wired | Verification |
|---|---|---|
| Transformer | Full/local/linear/chunked attention; RoPE/ALiBi/relative/none position behavior; LayerNorm/RMSNorm. | Causal invariance and variant-specific module tests. |
| Recurrent | RNN/GRU/LSTM cell selection; `multi_scale` uses separate fast-rate and half-rate recurrent branches. | Fast/slow hooks and exact parameter-formula audit. |
| Episodic memory | FIFO/ring/key-value storage; content/cosine/top-k reads; append/gated writes. | Tests prove storage, read, and write variants change runtime output. |
| Hierarchical memory | Separate working, episodic, and optional long-term tiers; none/periodic/gated consolidation. | Tests verify long-term tier occupancy and distinct consolidation events/outputs. |
| Retrieval augmented | Dense/sparse/hybrid index scoring; learned/BM25/hybrid retrieval; cross-attention/gated fusion. BM25 index is built from training-prompt byte tokens only. | BM25 document selection, index-type behavior, fusion parameter shape, and candidate factor wiring tests. |
| State space | Selective/diagonal/gated state updates; sequential/chunked/parallel scan. | Scan-equivalence, causal, and numerical tests. |
| Iterative reasoning | Latent-recurrent/scratchpad refinement; fixed/adaptive halting with per-sample execution tracking. | Per-sample halting and mechanism tests. |
| Dynamic compute | Update/early-exit/token-router/retain-write gates; adaptive-depth/fixed-depth policies. Token-router dispatches selected token rows through the block. | Gate-specific output/execution tests and per-token depth accounting. |
| Mixture of experts | Top-1/top-2 token-choice routing; expert-choice capacity routing; auxiliary load-balancing loss. | Expert execution/load tests; auxiliary loss is added to candidate training loss at weight 0.01. |
| Hybrid | All six declared interface types now have distinct forward paths; combination selects the component composition. | Pairwise interface output tests and candidate interface wiring test. |

## Current validation

- Latest verification commit `3794e379103e20423b05890ae557ae32d12da65e`: G0 compilation and 100-candidate instantiation/gradient audit succeeded.
- Foundation validation on the same commit: test job and Ruff completed successfully. The suite contains 156 tests.
- The corrected G1 100-candidate screen is run `48556220406`, checked out at `1eeae9e8e6308081a1ff5f8e34b62654d05a9ea7`. At the latest poll, 33/100 candidate jobs had completed, with zero failures.
- G2 run `48550444996` completed 120/120 candidate-seed jobs and validated 40 candidates × 3 seeds. It ran before the factor-fidelity corrections. Its best observed synthetic OOD result was EPI-005 at 91.67% mean exact match, but candidate variants that previously shared runtime paths make that leaderboard a family/profile baseline, not a valid final factor-level ranking.

## Required next steps

1. Finish the corrected G1 screen and aggregate its 100 reports.
2. Create a fresh Pareto manifest from the corrected G1 report set.
3. Re-run G2 on the corrected runtime with three fixed seeds and 1,000 steps per candidate.
4. Promote the strongest corrected candidates to multi-task G3: delayed retrieval, compositional rules, causal intervention, grid planning, and selective unknown.
5. Run multi-seed ablations and parameter/compute-normalized comparisons before selecting a model for 0.1B scale-up.

## Promotion rule

A candidate may be promoted only when its declared factors are runtime-effective, its implementation audit passes, and its multi-seed results are compared under the same task/data/compute protocol. Blueprint count and successful instantiation alone do not establish 100 distinct executable architectures.
