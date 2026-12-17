# AGI-10M RWKV Family Design — Candidate F10-RWKV-003

**Status:** F10-RWKV-003 compiler, parameter audit, forward/backward, finite-gradient, causal-prefix, streaming-equivalence, reset/batch-isolation, bounded-decay, and long-state tests passed in GitHub Actions on 2026-12-17. No training run has been performed.

## 1. Why this candidate

The family-native registry's first five RWKV entries expose materially different mechanisms. F10-RWKV-003 is selected as the first compiler target because its declared factors map most directly to the established RWKV block decomposition:

- time mix: `time_decay`
- channel mix: `squared_relu_mlp`
- decay parameterization: `input_conditioned`
- head size: 96
- depth: 6

This is a research variant, not a claim of exact RWKV-4, RWKV-5, RWKV-6, or RWKV-7 reproduction. The time-mix WKV path uses raw receptance as the matrix-state query and a SiLU output gate, following the later RWKV matrix-state design direction; channel mixing retains a sigmoid receptance gate. The 96-wide head is a candidate-specific design choice; published RWKV-V5 material commonly describes head size 64. The implementation must record this deviation.

## 2. Mechanism contract

### 2.1 Token shift and time mix

For each layer, retain the previous normalized input (x_{t-1}). Produce separate shifted mixtures for receptance, key, value, and gate:

[
x^{(a)}_t = mu_a odot x_t + (1-mu_a)odot x_{t-1},
quad a\in\{r,k,v,g\}.
]

Project these to (r_t,k_t,v_t,g_t). The mix vectors (mu_a) are trainable per-channel parameters. This makes the one-token recurrent state explicit and supports streaming equivalence tests.

### 2.2 Input-conditioned WKV recurrence

Use a per-head matrix state (S_t\in\mathbb{R}^{d_h\times d_h}) and a data-dependent, numerically bounded decay vector (w_t\in(0,1)^{d_h}). For each head:

[
S'_t = \operatorname{diag}(w_t)S_{t-1} + k_t^\top v_t,
qquad
y_t = r_t\left(S_{t-1}+\operatorname{diag}(u)k_t^\top v_t\right).
]

The reference implementation produces input-conditioned row decay as `decay = exp(-exp(clamp(decay_base + decay_projection(xg), -5, 3)))`. The row convention is explicit: the decay vector multiplies the first WKV matrix axis. The float32 clamp interval [-5, 3] keeps computed decay strictly positive (approximately 1.9e-9 to 0.9933), avoiding underflow to zero. This is a compact Finch-inspired dynamic-decay variant, not the exact LoRA parameterization used by published RWKV-V6.

This recurrence is the compact recurrent form of the RWKV matrix-valued WKV update. It must not be replaced with generic attention or a generic RNN cell.

### 2.3 Channel mix

Implement the declared squared-ReLU channel MLP:

[
k'_t = W_k x^{(k')}_t,
quad
v'_t = W_v\,\operatorname{ReLU}(k'_t)^2,
quad
o'_t = \sigma(W_r x^{(r')}_t)\odot v'_t.
]

The channel-mix path has its own previous-input shift state. Keep time-mix and channel-mix state separate.

### 2.4 Residual block

Use pre-normalization and residual additions around TimeMix and ChannelMix. State layout must expose, per layer, the previous normalized token input for each shift path plus the WKV matrix state. The model-level byte embedding/output weight tying policy must be explicit in the parameter solver and implementation.

## 3. Required implementation outputs

The compiler must emit:
- resolved width, depth, head count, head size, FFN width and all projection shapes;
- exact trainable parameter count and formula breakdown;
- recurrent state shape and bytes per sequence;
- full-sequence and one-token-step execution modes;
- explicit unsupported-mechanism errors (no silent remapping);
- machine-readable compiler report with candidate ID and semantic label.

## 4. Parameter budget approach

Target: 10,000,000 trainable parameters with the registry tolerance of ±1%.

Solve integer dimensions over a constrained search, rather than guessing a hidden width. The parameter equation must include:
- byte embedding/output table (counted once if tied);
- all per-layer normalization scales/biases;
- all TimeMix projections, biases, mix vectors, decay projections and decay parameters;
- all ChannelMix projections, biases and shift vectors;
- output head and any final normalization.

The solver's formula must be tested against instantiated PyTorch parameter counts for every emitted configuration. The report must disclose the selected width and exact count; no estimate may be presented as measured.

## 5. Validation gates

1. Parameter formula equals instantiated trainable parameter count and falls within ±1%.
2. Full-sequence output equals repeated token-step output with carried recurrent state, within declared floating-point tolerance.
3. Prefix causality: changing future tokens cannot change earlier outputs.
4. Finite forward values, finite loss, and finite gradients for every trainable tensor.
5. State reset and batch-isolation tests prevent cross-sequence leakage.
6. Decay remains finite and bounded over long synthetic sequences.
7. The CI compiler report records CPU tokens/sec, process-wide peak RSS, and state bytes; peak RSS includes interpreter and model memory and is not model-only. Two short CI samples recorded 352.09 tokens/s (0.1363 s) and 203.10 tokens/s (0.2363 s) under batch 1 × 24 tokens × 2 iterations; this variation reflects short-run runner noise and is not a throughput ranking.
8. Matched-token-budget training and held-out evaluation remain separate promotion gates.

## 6. Semantic boundaries

- This design is RWKV-inspired and uses the declared F10-RWKV-003 factor combination; it is not a byte-for-byte reproduction of a published checkpoint or a specific RWKV release.
- The dynamic decay branch is intended to reflect the input-conditioned recurrence family; its exact parameterization and numerical bounds must be frozen in code and tests.
- Matrix-state WKV costs (O(d_h^2)) state per head. The compiler must report state memory, not only parameter count.
- No architecture winner can be selected from parameter count or smoke tests alone.

## 7. Implementation checkpoint

- Added `src/agi_ai/rwkv_family.py`, a family-specific parameter solver and token-step matrix-state reference model.
- Added `scripts/compile_agi_10m_rwkv_candidates.py` and `tests/test_agi_10m_rwkv_compiler.py`.
- The compiler is configured for `F10-RWKV-003` and records its custom semantics; it does not claim exact published RWKV checkpoint reproduction.
- Core runtime smoke passed in runs 50019000485, 50019010931, and 50019010904. Extended RWKV validation and CPU benchmark passed in Architecture Push run 50020387122, Architecture PR run 50020396138, and Foundation PR run 50020396027. Candidate-specific AGI-10M matched-budget training runs remain 0.

## 8. References

- RWKV official architecture history and mechanism notes: https://wiki.rwkv.com/basic/architecture
- RWKV-4 paper (EMNLP 2023): https://aclanthology.org/2023.findings-emnlp.936/
- Eagle and Finch (RWKV-5/6) paper: https://openreview.net/forum?id=FUl4XAwNJN

