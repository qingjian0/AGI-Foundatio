# UAGI-023 — Exact-budget sparse expert recurrent prototype

**Status:** implementation committed; CI validation pending.  
**Branch:** `research/uagi-023-sparse-expert-prototype`  
**Purpose:** compare a sparse expert allocation against the UAGI-022 dense 1.296M-parameter M-tier model.

## 1. Exact parameter allocation

The model uses a 256-byte vocabulary, hidden size 360, one shared rank-52 recurrent transform, eight rank-202 experts, and a bias-free router.

| Component | Calculation | Parameters |
|---|---:|---:|
| Tied byte embedding/output table | 256 × 360 | 92,160 |
| Shared recurrent factors | 2 × 360 × 52 | 37,440 |
| Router | 360 × 8 | 2,880 |
| Eight experts | 8 × 2 × 360 × 202 | 1,163,520 |
| **Total** | | **1,296,000** |

The constructor checks the instantiated trainable parameter count against the exact budget. The counter counts unique trainable tensor objects once.

## 2. Total versus active parameters

With top-k = 2, each token uses:
- shared embedding/output table and shared recurrent factors: 129,600;
- router: 2,880;
- two selected experts: 2 × 145,440.

Therefore the per-token active-parameter count is **423,360**, while the total stored trainable parameter count is **1,296,000**. The model exposes active counts for configurable k:
- k=1: 277,920;
- k=2: 423,360;
- k=8: 1,296,000.

This is an accounting definition for parameters participating in one token's forward path. It is not a FLOP estimate or a measured throughput claim.

## 3. Routing and gradient behavior

At each byte step:
1. Add the byte embedding to the recurrent state.
2. Apply the shared low-rank residual transform.
3. Compute router scores from the current state.
4. Select top-k experts and normalize selected scores with softmax.
5. Dispatch only rows selected for each expert through that expert's low-rank transform.
6. Combine selected expert deltas and update the recurrent state.
7. Project the state through the tied embedding table.

The implementation uses per-expert batch sub-selection. It avoids evaluating expert matrix multiplications for rows not routed to that expert, but it is a correctness prototype rather than a fused/optimized sparse kernel. The Python dispatch loop may dominate at small batch sizes.

Selected experts receive gradients; experts not selected in a batch have no gradient path for that batch. Router gradients flow through the selected top-k scores and their softmax weights. The discrete top-k membership itself is not differentiable.

## 4. Tests added

- exact instantiated total parameter count;
- agreement between the allocation formula and parameter manifest;
- active-parameter counts at k=1, 2, and 8;
- forward shape, finite outputs, and routing-count conservation;
- finite router gradients and selected/inactive expert gradient behavior;
- chunked-streaming equivalence, including accumulated routing counts;
- rejection of incorrect budgets and invalid top-k settings.

## 5. Comparison protocol

Compare this model with the UAGI-022 dense M-tier model at the same total parameter budget. Report separately:
- total and active parameters;
- per-expert token loads, load entropy, and dead-expert fraction;
- router gradient norms and expert gradient norms;
- forward/backward latency, tokens per second, and peak memory;
- optimizer updates, token exposure, and compute;
- free-generation and constrained metrics on the redesigned IID and OOD benchmark slices.

A sparse architecture is not a capability improvement merely because its active parameter count is lower. It must demonstrate improved compute/quality trade-offs under matched evaluation conditions. The UAGI-019 result remains the relevant warning: numerical stability or architectural novelty does not establish causal reasoning.

## 6. Explicit non-claims

This slice does not implement the UAGI-020 B0–B4 objective arms, the redesigned causal benchmark, fused sparse kernels, multi-node expert parallelism, or confirmatory capability training. It does not establish faster execution, better generalization, or AGI. The L/XL architecture decision remains gated on measured dense-versus-sparse M-tier results.
