# Architecture factor fidelity audit

Date: 2026-12-10  
Audited branch: `research/architecture-search-100`  
Audited source: `src/agi_ai/architecture_modules.py`, `scripts/compile_architecture_candidates.py`, and the G1/G2 candidate runners.

## Why this audit exists

G0 verifies that candidate graphs compile, parameter formulas match instantiated modules, forward passes work, and gradients are present. Those checks do **not** prove that every declared architecture factor changes runtime behavior. The first G1/G2 reports exposed repeated metrics across candidates whose factor labels differ. This audit records the factor-to-runtime gaps before interpreting the 100-candidate leaderboard.

## Factor coverage matrix

| Family | Declared factors | Current runtime coverage | Gap to close |
|---|---|---|---|
| Transformer | attention, position, norm | Attention/position/norm branches are passed into `TransformerBlock`; causal tests exist. | Add candidate-level factor effect tests for all generated combinations and verify parameter formulas per factor. |
| Recurrent | cell, state | RNN/GRU/LSTM cell selection is implemented. | `state=multi_scale` is not consumed by `CompiledCandidateModel._build_core`; add an actual multi-scale state path or remove the factor from the catalog. |
| Episodic memory | memory, read, write | All candidates instantiate the same `MemoryController`; it always uses a dot-product top-k read and append/truncate storage. | Implement FIFO/ring/key-value storage distinctions, content/cosine/top-k reads, and append/gated writes; pass factors into the module. |
| Hierarchical memory | tiers, consolidation | Candidates instantiate the same hierarchical controller; the only difference is a fourth projection and runtime slot count. | Implement separate working/episodic/long-term tiers and none/periodic/gated consolidation; pass factors into the module. |
| Retrieval augmented | index, retriever, fusion | Learned vs non-learned projection and cross-attention vs smaller fusion stack are partly represented. | Dense/sparse/hybrid index types are not distinct; BM25/hybrid retriever semantics are not implemented; distinguish all declared options. |
| State space | ssm, scan | Selective/diagonal/gated update and sequential/chunked/parallel scan branches are implemented. | Add candidate-level numerical, causality, and scan-equivalence checks for every generated factor combination. |
| Iterative reasoning | refinement, halting | Latent-recurrent vs scratchpad module shapes and adaptive vs fixed halting are represented. | Add per-candidate tests that refinement and halting factors alter the actual execution path. |
| Dynamic compute | gate, policy | Adaptive-depth vs fixed-depth policy is partly represented. | `gate=update/early_exit/token_router/retain_write` is not consumed; implement distinct gate semantics and test token/sample execution. |
| Mixture of experts | router, experts, balance | Expert count and top-1/top-2 dispatch are implemented. | `balance=aux_loss/expert_choice` is ignored; implement and measure balancing policy and auxiliary training signal. |
| Hybrid | combination, interface | Combination selects a different module composition. | The declared interface type is not consumed; implement interface-specific fusion or reduce the catalog to supported interfaces. |

## Interpretation of current experiments

- The completed G1 screen (100 candidates, 50 steps, seed 17) is a low-budget screen only.
- G2 (40 Pareto survivors, seeds 17/29/43, 1,000 steps) is currently running against the pre-audit runtime implementation.
- Strong results from episodic/hierarchical memory are useful evidence for those broad families, but repeated scores across differently labeled memory policies cannot be interpreted as a ranking of the unimplemented policies.
- Dynamic-compute results likewise cannot isolate gate type until the gate factor is wired into runtime behavior.
- The G2 run is retained as a family/profile baseline. It is not the final factor-level architecture selection.

## Required correction sequence

1. Wire every declared factor into module construction and runtime execution, or remove unsupported values from the candidate catalog.
2. Update compiler parameter formulas whenever the factor introduces trainable parameters.
3. Add tests that prove factor variants differ in the expected observable way (read/write hooks, storage state, routing masks, expert loads, consolidation events, or outputs).
4. Re-run G0 compilation, 100-candidate instantiation/parameter audit, Foundation tests, and Ruff.
5. Re-run G1/G2 on the corrected runtime before using candidate-level rankings.
6. Advance the strongest corrected candidates to multi-task G3 (delayed retrieval, compositional rules, causal intervention, grid planning, selective unknown), with matched seeds and OOD splits.

## Promotion rule

A candidate may be promoted only when its declared factors are runtime-effective, its implementation audit passes, and its multi-seed results are compared under the same task/data/compute protocol. Blueprint count and successful instantiation alone do not establish 100 distinct executable architectures.
