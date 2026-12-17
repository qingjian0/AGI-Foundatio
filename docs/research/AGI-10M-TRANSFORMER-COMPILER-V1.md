# AGI-10M Transformer family compiler v1

## Selected candidate

The first family-native candidate sent to a real compiler is \`F10-TRF-026\`:

- Attention: \`full_mha\`
- Position: \`rope\`
- Depth: 2
- Context: 4096
- Norm: \`layernorm\`
- FFN expansion target: 1.5

This candidate was selected because its mechanism factors have an explicit faithful implementation in the initial compiler slice. This does not imply that the other 39 Transformer variants are supported.

## Budget solution

The integer budget solver searches hidden and FFN widths while preserving candidate depth, norm, attention, positional mechanism, and expansion target. It selects:

- Hidden width: 836
- FFN width: 1254
- Attention heads: 11
- Head dimension: 76
- Rotary dimension: 76
- Layers: 2
- Formula parameter count: 10,019,460
- Relative error from 10,000,000: +0.1946%, within the registry's ±1% budget.

The formula includes the tied 256-token embedding/output matrix, outer normalization, two affine pre-norms per layer, QKV/output projections, and both FFN projections including biases. The compiler independently measures \`sum(p.numel())\` on the instantiated PyTorch module and requires an exact match to the formula.

## Runtime checks

The CI compiler command instantiates the candidate and checks:

- output shape and finite logits;
- a backward pass with finite gradients present on every trainable tensor;
- causal-prefix invariance when only a future token is changed;
- the exact measured parameter count and ±1% target budget.

The implementation only accepts \`full_mha + rope\` and RMSNorm/LayerNorm. Other attention and position variants raise an explicit unsupported-mechanism result. They are not silently mapped to dense attention or RoPE.

## Evidence boundary

- This is one candidate-specific implementation path, not all 40 Transformer variants.
- Candidate-level training runs remain zero.
- Runtime smoke checks are correctness tests, not evidence of learning quality, throughput, or generalization.
- No 10M architecture has been promoted as a winner.
