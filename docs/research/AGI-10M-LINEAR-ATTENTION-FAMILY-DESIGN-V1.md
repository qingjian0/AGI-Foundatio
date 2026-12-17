# AGI-10M Linear-Attention Family Design — F10-LIN-019

**Status:** standalone compiler and runtime validation passed in Architecture CI run 50053114131.  
**Candidate:** `F10-LIN-019`  
**Claim boundary:** ELU+1 causal linear-attention reference, not an exact RetNet, GLA, or DeltaNet reproduction.

## 1. Candidate factors

| Axis | Value |
|---|---|
| kernel_map | `elu_plus_one` |
| feature_dim | 384 |
| recurrent_update | `additive_accumulator` |
| position | `none` |
| depth | 3 |
| context | 2048 |

This candidate matches the family contract's currently supported ELU+1 additive-accumulator path. Other kernel maps, delta-rule updates, and position mechanisms remain unsupported until their equations and tests are implemented.

## 2. Recurrence

For each layer and time step:

[
q_t = phi(W_q operatorname{Norm}(x_t)),quad
k_t = phi(W_k operatorname{Norm}(x_t)),quad
v_t = W_v operatorname{Norm}(x_t)
]

[
phi(u)=operatorname{ELU}(u)+1
]

[
S_t=S_{t-1}+k_t v_t^	op,qquad
z_t=z_{t-1}+k_t
]

[
o_t=rac{q_t^	op S_t}{q_t^	op z_t+epsilon},qquad epsilon=10^{-6}
]

The state consists of a feature/value accumulator (S_tinmathbb{R}^{384	imes d_v}) and a feature normalizer (z_tinmathbb{R}^{384}). Both are reset to zero for a new sequence. Positive ELU+1 features keep the normalization denominator non-negative.

The layer applies an output projection and residual connection, followed by a 2× SiLU feed-forward residual. No (T	imes T) attention matrix is materialized; execution uses the recurrent token-step form.

## 3. Exact parameter budget

The proposed model uses one attention head, tied byte input/output embeddings, RMSNorm vectors, and a 2× FFN. For hidden width (d), feature dimension (m), FFN width (f=2d), and depth (L):

[
P=256d+2d+
Lleft(2dm+2m+2d^2+5d+2df+fight)
]

For the registry values (m=384), (L=3), the integer budget search selects:
- hidden width (d=677);
- feature dimension (m=384);
- FFN width (f=1,354);
- depth (L=3);
- **10,000,917 trainable parameters (+0.00917%)**.

The recurrent state uses (3(384	imes677+384)=781,056) float32 values, or **3,124,224 bytes per sequence**. This is runtime state, not trainable parameters.

The parameter count is an algebraic design calculation. It becomes validated only after a compiler confirms equality with instantiated PyTorch parameter tensors.

## 4. Runtime gates

- Formula count equals instantiated PyTorch trainable parameter count.
- Forward output is finite and shaped ([B,T,256]).
- Every trainable tensor receives a finite gradient.
- Full-sequence output equals chunked streaming output with carried state.
- Causal-prefix invariance: changing a suffix does not change earlier logits.
- Reset state produces deterministic independent sequences.
- Batch isolation: processing two streams together equals processing each independently.
- Unsupported kernel/update/position axes fail explicitly.
- Tied embedding initialization and initial byte-LM logits remain within the shared smoke calibration gate.

## 5. Research basis and semantic boundary

Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (ICML 2020), derive causal kernelized attention as recurrent updates to a key/value matrix and key normalizer. The ELU+1 positive feature map is the reference choice in that formulation. This candidate uses that recurrence with registry-selected dimensions and a small FFN; it does not reproduce the separate retention, gated-linear, or delta-rule mechanisms.

Reference: https://proceedings.mlr.press/v119/katharopoulos20a.html

## 6. Promotion gates

The compiler/runtime pass makes this the fourth executable family candidate. It does not establish a performance win. F10-LIN-019 must pass its own parameter and runtime tests, join the shared matched-token-budget pilot, and then enter the held-out long-context, delayed-recall, causal-intervention, and compositional-generalization suite.


## 7. Implementation checkpoint

The standalone implementation is now represented by:
- src/agi_ai/linear_attention_family.py — parameter solver, tied-byte model, explicit recurrent state, and per-token ELU+1 key/value updates.
- scripts/compile_agi_10m_linear_attention_candidates.py — reproducible compiler report and runtime smoke.
- tests/test_agi_10m_linear_attention_compiler.py — formula equality, finite gradients, stream/chunk equivalence, causality, reset, batch isolation, long-run finiteness, and unsupported-mechanism rejection.

The shared trainer and seven-candidate CI matrix include F10-LIN-019. Its measured runtime status will only be promoted after the corresponding workflow passes; this implementation checkpoint does not claim training or an architecture win.


## 8. CI validation result (2026-12-17)

Architecture workflow run 50053114131 completed successfully. The instantiated parameter count matches the formula at 10,000,917. All 45 trainable tensors receive finite gradients. Forward output, chunked streaming equivalence, causal-prefix invariance, state reset, batch isolation, and long-sequence finite-state gates passed. The same CI workflow also completed the one-step training-path smoke for all seven matrix candidates. F10-LIN-019's 4-byte/one-update smoke loss was 5.8286219 nats per byte with maximum absolute logit 1.7396600. Formal matched-budget training remains unrun.


## 9. Final integrated verification

Architecture workflow run **50055530046** passed on 2026-12-17, including the deterministic 1,000-spec registry check, family-contract and factor-applicability audits, all four selected family compiler/runtime steps, seven-candidate one-step training smoke, calibration checks, and the targeted 60-test pytest suite.

The final candidate-level audit distinguishes catalogue rows from implementations: F10-LIN-019 is one of 40 linear-attention specifications; only that selected linear-attention candidate is runtime-smoke validated. Across the whole registry, 4 candidate variants are instantiated and runtime validated (3 ordinary smoke, 1 RWKV extended validation), 996 are schema-generated only, and formal matched-budget training remains unrun.

The CI artifact includes the reproducible linear-attention compiler report: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50055530046/artifacts/17117436766
