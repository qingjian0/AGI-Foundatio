# AGI-100M Linear-Attention Reference Budget V1

**Status:** parameter budget solved; 100M model not instantiated, runtime-validated, or trained.

## 1. Reference basis

Use runtime-validated 10M candidate F10-LIN-019 as one controlled scaling reference. It uses ELU+1 positive features, additive recurrent key/value accumulation, no positional mechanism, three layers, and tied 256-symbol byte embeddings. This is a scaling specification, not an architecture winner.

## 2. Solved dimensions

| Field | Value |
|---|---:|
| Target parameters | 100,000,000 |
| Formula count | 99,971,370 |
| Absolute difference | 28,630 |
| Relative error | 0.02863% |
| Hidden width | 2,286 |
| Feature dimension | 384 |
| FFN width | 4,572 |
| Layers | 3 |
| Context target | 2,048 |
| Vocabulary | 256 |
| Embeddings | tied |

Formula: Vd + 2d + L(2dm + 2m + 2d² + 5d + 2df + f), where V=256, d=2286, m=384, L=3, f=4572.

The 99,971,370 count is a formula result within the declared 1% tolerance. It is not yet a measured instantiated parameter count.

## 3. State and memory planning

Recurrent state estimate: 2,634,624 float32 elements or 10,538,496 bytes per sequence. This excludes activations and temporary buffers.

FP32 parameters, FP32 gradients, and two FP32 Adam moments require a lower-bound subtotal of 1,599,541,920 bytes (about 1.49 GiB), before activations, recurrent state, temporary buffers, and allocator overhead. Actual training memory will be higher.

## 4. Promotion gates

1. Implement a 100M constructor using this immutable dimension manifest.
2. Assert formula count equals instantiated trainable parameter count exactly.
3. Test forward/backward, finite gradients, causal-prefix invariance, chunked-stream equivalence, state reset, batch isolation, and long-context stability.
4. Measure peak memory and throughput at declared context and batch sizes.
5. Run matched-budget training with identical tokenizer, data hash, optimizer, seeds, and token budget.
6. Keep unpromoted until multi-seed held-out results exist.

## 5. Evidence boundary

- 10M source candidate: runtime-smoke validated.
- 100M dimensions: formula-solved.
- 100M instantiation: not done.
- 100M training: zero runs.
- Architecture winner: none.

Machine-readable dimensions and accounting are in experiments/architecture-search/agi-100m-linear-attention-reference-v1.json.
