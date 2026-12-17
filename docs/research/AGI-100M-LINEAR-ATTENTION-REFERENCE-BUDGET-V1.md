# AGI-100M Linear-Attention Reference Budget V1

**Status:** exact parameter count, full-context CPU forward/backward, and a separate real AdamW update validated; no formal training.

## 1. Reference basis

Use runtime-validated 10M candidate F10-LIN-019 as one controlled scaling reference. It uses ELU+1 positive features, additive recurrent key/value accumulation, no positional mechanism, three layers, and tied 256-symbol byte embeddings. This is a scaling reference, not an architecture winner.

## 2. Solved and instantiated dimensions

| Field | Value |
|---|---:|
| Target parameters | 100,000,000 |
| Formula count | 99,971,370 |
| Instantiated trainable parameters | 99,971,370 |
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

The formula and the CPU-instantiated trainable parameter count match exactly. The model was executed with batch 1 and sequence length 2 on CPU; logits were finite and all 45 trainable tensors received finite gradients. The run is recorded in workflow run [50163069196](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50163069196).

## 3. State and memory planning

Recurrent inference state: 2,634,624 float32 elements or 10,538,496 bytes (about 10.06 MiB) per sequence.

The 64-token non-reentrant activation-checkpoint path is enabled by default during gradient-enabled training. At the declared context 2,048 this creates 32 checkpoint chunks. The aggregate recurrent checkpoint-boundary state estimate is 337,231,872 bytes (about 321.6 MiB) per sequence across all chunks.

This boundary estimate excludes checkpointed hidden-chunk inputs, other activations, gradients, optimizer state, temporary buffers, and allocator overhead. It is not a measured end-to-end peak-memory figure.

FP32 parameters, FP32 gradients, and two FP32 Adam moments require a lower-bound subtotal of 1,599,541,920 bytes (about 1.49 GiB), before activations and runtime overhead. The CI CPU smoke allocated AdamW first/second moments (799,770,960 bytes), executed one update, and reached 2,197,282,816 bytes process peak RSS (about 2.05 GiB) at sequence length 2. Context-2,048 memory has not been measured.

## 4. Promotion gates

1. Exact formula-to-instantiated parameter equality: passed.
2. Real CPU short-sequence forward/backward and finite gradients: passed.
3. Eager-vs-checkpointed logits and parameter-gradient equivalence regression: passed in CI.
4. Profile batch 1 at sequence lengths 8, 64, 256, and 2,048; record peak RSS and throughput.
5. Profile long-context memory with AdamW plus checkpointing at sequence length 2,048.
6. Run matched-budget multi-seed training with identical tokenizer, data hash, optimizer, seeds, and token budget.
7. Keep unpromoted until held-out capability evaluation exists.

## 5. Evidence boundary

- 10M source candidate: runtime-smoke validated.
- 100M formula and instantiated parameter count: exact match.
- 100M CPU forward/backward: passed at batch 1, sequence length 2.
- Activation checkpointing: regression-tested against eager outputs and gradients; CI passed.
- Context-2,048 training peak memory: not yet measured.
- One AdamW optimizer update: passed on CPU.
- Formal 100M training runs: 0.
- Architecture winner: none.

Machine-readable dimensions, memory accounting, and runtime evidence are in `experiments/architecture-search/agi-100m-linear-attention-reference-v1.json`.

## 7. Full-context CPU evidence

Batch 1, sequence length 2,048, one CPU thread, PyTorch 2.16.0+cpu, 64-token checkpointing:

- Forward: 55.303 s (37.03 tokens/s).
- Backward: 147.476 s (13.89 tokens/s).
- Peak RSS after backward: 3,037,753,344 bytes (about 2.83 GiB).
- All 45 trainable tensors received finite gradients.
- CI: [50166171324](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50166171324).

No AdamW step was included in the 2,048-token profile. A separate short-sequence smoke verified one AdamW update and 799,770,960 bytes of moment tensors.

Full-context plus AdamW peak and GPU performance remain unmeasured.