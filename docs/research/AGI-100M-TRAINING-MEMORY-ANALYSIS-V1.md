# AGI-100M Training Memory Analysis V1

**Status:** 100M CPU forward/backward and one AdamW optimizer update passed with 64-token activation checkpointing; full-context memory remains unmeasured.

## 1. Verified runtime baseline

The 100M reference was instantiated on CPU with PyTorch 2.16.0+cpu, one thread, batch 1, and sequence length 2.

| Measurement | Result |
|---|---:|
| Trainable parameters | 99,971,370 |
| Formula-to-instantiated count | exact |
| FP32 parameters | 399,885,480 bytes |
| FP32 gradients | 399,885,480 bytes |
| Trainable tensors with finite gradients | 45 / 45 |
| Process peak RSS after AdamW step | 2,197,282,816 bytes (about 2.05 GiB) |
| Model initialization | 0.404 s |
| Forward | 0.924 s |
| Backward | 0.542 s |
| AdamW moment tensors | 799,770,960 bytes |
| AdamW step time | 0.657 s |
| Process peak RSS after backward | 1,400,139,776 bytes (about 1.30 GiB) |
| Workflow evidence | [50163875896](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50163875896) |

The CI run also allocated both AdamW moment tensors and executed one parameter update. All parameters remained finite and the first trainable tensor changed. This is one optimizer-step smoke test, not a formal training run.

## 2. Inference state versus training activations

The recurrent inference state across all three layers is:

- 2,634,624 FP32 elements per sequence;
- 10,538,496 bytes (about 10.06 MiB) per sequence.

The eager token-by-token implementation forms a distinct prefix accumulator at each position. A first-order state-scaling estimate for context 2,048 is:

`10,538,496 bytes × 2,048 = 21,582,839,808 bytes ≈ 20.10 GiB`

This is an analytical estimate of a potentially retained recurrent-state component, not a measured full training peak. It excludes all other activations and overhead.

## 3. Chunked activation checkpointing

The model uses non-reentrant activation checkpointing in 64-token chunks during gradient-enabled training. Each checkpoint replays its chunk during backward instead of retaining every internal token-level recurrence in the outer graph.

For context 2,048:

- checkpoint chunks: 32;
- recurrent boundary-state size per sequence: 10,538,496 bytes;
- recurrent boundary-state storage across the 32 chunks: 337,231,872 bytes (about 321.5 MiB).

This estimate excludes hidden chunk inputs, normal activations outside the checkpoint, gradients, Adam moments, temporary buffers, and allocator overhead. It is a boundary-state estimate, not a complete memory forecast.

A regression test compares eager and checkpointed logits and all parameter gradients on a sequence crossing multiple chunk boundaries. The Architecture Push CI passed on commit `3118255a7f9f2e62ebc8b4b569bfb10128b03575`.

## 4. Parameter and optimizer lower bound

| Component | FP32 bytes |
|---|---:|
| Parameters | 399,885,480 |
| Gradients | 399,885,480 |
| Adam first and second moments | 799,770,960 |
| Subtotal | 1,599,541,920 (~1.49 GiB) |

This excludes activation tensors, recurrent boundaries, optimizer implementation overhead, temporary buffers, and allocator fragmentation. AdamW states have not yet been allocated in a real run.

## 5. Next profiling gates

1. Profile batch 1 at sequence lengths 8, 64, 256, and 2,048; record peak RSS and throughput.
2. Add a real AdamW optimizer-step smoke and measure optimizer-state allocation.
3. Validate long-context numerical stability and chunk-boundary equivalence.
4. Finalize the 100M memory budget only after full-context profiling.
5. Begin matched-budget training only after corpus source approvals and assembly gates are complete.

## 6. Evidence boundary

- Exact parameter count: verified by CPU instantiation.
- Two-token forward/backward: passed on CPU with the default checkpointed training path.
- Finite gradients: 45/45 tensors.
- Eager/checkpoint output and gradient equivalence: passed in targeted CI regression.
- Context-2,048 training memory: not yet measured.
- One AdamW update: passed; formal 100M training: not run.
- Architecture promotion: not approved.
