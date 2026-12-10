# 100-Candidate Architecture Fidelity Audit

Date: 2026-12-10  
Audited revision: `ac2c197d7df8baecec565af7ca0759828471f8f5`

## Executive result

G0 proves that all 100 candidates instantiate, match their declared trainable-parameter formulas exactly, produce finite forward outputs, and receive finite gradients. It does **not** prove that each candidate implements the behavior declared by its graph specification.

The current implementation is a useful executable scaffold, not yet a faithful implementation of all ten architecture families. G1 ranking is blocked until the behavior gaps below are either implemented or explicitly removed from the candidate specification.

## Confirmed fidelity gaps

| Family / mechanism | Graph specification | Current module behavior | Status |
|---|---|---|---|
| Transformer variants | attention mode, position encoding, norm choice, local window | causal full attention; relative bias only for relative position; RoPE, local attention, and several declared variants are not implemented | Partial |
| Episodic / hierarchical memory | external slots, read/write policy, tiers, consolidation | GRU controller plus projections; external-memory buffer is initialized but never addressed or written | Not faithful |
| Retrieval augmented | retriever, index type, top-k, fusion | learned projection and residual MLP; retrieval index buffer is empty and never queried | Not faithful |
| Dynamic compute | gate policy, min/max depth, adaptive execution | all Transformer blocks always execute; gate applies a residual modulation after the stack | Not faithful |
| MoE | sparse top-k expert dispatch | all experts execute densely, then selected outputs are gathered | Not faithful; active-compute accounting is theoretical |
| Iterative reasoning | shared refinement and adaptive halting | fixed iteration count; adaptive factor changes state blending but does not halt early | Partial |
| State-space | scan mode and selective state update | convolutional/projection block; no declared scan implementation is selected | Partial |

## G1 admission rule

Do not compare these candidates as if their advertised mechanisms were already active. For every candidate, persist:

1. declared graph behavior;
2. implemented behavior;
3. fidelity status (`faithful`, `partial`, `scaffold_only`);
4. measured active parameters and executed FLOPs, not formula-only estimates;
5. mechanism-level tests and runtime counters.

A family may enter G1 only after its required mechanisms pass tests, or after its graph specification is narrowed to match the actual implementation. In particular, MoE dense execution cannot claim sparse-compute advantage, and memory/retrieval candidates cannot claim external memory or retrieval capability while those stores are unused.

## Next implementation sequence

1. Transformer: implement causal RoPE, local attention windows, and declared normalization/attention variants.
2. Memory: define per-example runtime state, differentiable read, write/update, reset, and hierarchical consolidation semantics.
3. Retrieval: add a deterministic external index interface, top-k lookup, and measured fusion path.
4. Dynamic compute / iterative reasoning: implement actual conditional execution and report executed depth per sample.
5. MoE: dispatch only selected experts; count expert invocations and token-level active parameters.
6. SSM: implement and test the declared scan/update semantics.
7. Re-run G0, then run G1 only on fidelity-cleared candidates.

## Evidence boundary

This audit is a source-level implementation review plus regression tests for observable current behavior. It is not a performance benchmark and does not establish that any family is superior. The 100-candidate G0 parameter/gradient result remains valid within its stated scope.


## Follow-up implementation (2026-12-10)

Two high-impact mechanisms have now been upgraded from scaffold behavior:

- **MoE:** token-level top-k dispatch now invokes only experts selected for at least one token. Unselected expert parameters retain zero-valued gradient connections so the existing all-parameter gradient audit remains meaningful without executing those experts.
- **Dynamic compute:** adaptive-depth candidates now execute the first block, evaluate a learned gate, and skip later blocks for samples below the continuation threshold. Fixed-depth candidates retain their declared fixed-depth behavior. Skipped block and gate parameters retain zero-valued gradient connections for audit completeness.
- Runtime diagnostic: `last_executed_depth` records the number of blocks executed in the most recent dynamic forward pass.

Regression tests now force deterministic routing and gate values to prove that top-1 MoE executes one selected expert and adaptive compute can exit after the minimum one block.

These changes do not close the memory, retrieval, Transformer-variant, iterative-halting, or SSM fidelity gaps. The Foundation CI for the new commits is still the acceptance gate; G1 remains blocked until that run succeeds and the remaining mechanisms are addressed.
