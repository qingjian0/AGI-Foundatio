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


## Runtime memory and retrieval implementation (2026-12-10)

The next fidelity pass replaces two additional scaffold paths with observable runtime mechanisms:

- **Episodic / hierarchical memory:** the controller now processes the sequence stepwise, reads prior per-example hidden-state slots using learned query/key projections, writes the current state through a learned write projection, and applies FIFO capacity. Hierarchical candidates additionally use a learned consolidation gate. Runtime memory is local to each forward call and each batch example; it is not a shared persistent buffer.
- **Retrieval augmented:** the model exposes `set_retrieval_index([documents, width])` for a caller-supplied non-trainable vector index. Each token performs normalized similarity search, selects up to four entries, and fuses the weighted retrieval into the token representation. Hybrid SSM+retrieval and Transformer+memory candidates route through the corresponding runtime modules.
- **Parameter accounting:** these mechanisms reuse the declared trainable projections; runtime slots and retrieval vectors remain non-trainable and do not change the compiler's trainable parameter formulas.
- **Regression coverage:** tests check deterministic per-example memory behavior, retrieval-index consumption, and index-width validation. The complete 100-candidate gradient/parameter audit remains the CI acceptance gate.

This closes the earlier "memory never addressed or written" and "retrieval index never queried" gaps at the mechanism level. It does not yet establish long-horizon memory quality, retrieval accuracy, hierarchical consolidation quality, or benchmark performance. Transformer variants, iterative early halting, and faithful selective SSM scan remain outstanding.


## Transformer, iterative reasoning, and SSM follow-up (2026-12-10)

- **Transformer:** RoPE is applied to query/key pairs; local attention uses a causal window; chunked attention restricts attention to causal 64-token chunks; linear attention uses a causal positive-feature scan, with a learned per-head exponential distance decay when relative-position factors are selected. ALiBi uses deterministic per-head slopes. RMS and LayerNorm variants have equal affine parameter counts; RMS uses an affine RMS normalization module.
- **Iterative reasoning:** adaptive candidates now make one halt decision per sample from pooled token states, execute update blocks only for still-active samples, and expose both batch iteration count and per-sample executed-step counts.
- **State-space:** the block now performs an input-dependent recurrent state update. Sequential and chunked modes carry state across positions; parallel mode evaluates the equivalent causal recurrence with a vectorized prefix-weight reference implementation. Gated and diagonal variants alter the state-step parameterization.
- **Validation boundary:** these are mechanism-level implementations, not evidence of quality or efficiency. In particular, the parallel reference scan uses a pairwise prefix-weight matrix and is not yet an optimized linear-time associative scan. Candidate-family benchmarks, active FLOPs, throughput, memory use, and multi-seed results remain to be measured.
