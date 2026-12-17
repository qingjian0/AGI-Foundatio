# AGI-100M Training Memory Analysis V1

**Status:** full 2,048-token CPU forward/backward and a separate one-step AdamW smoke passed; combined full-context AdamW peak is not yet measured.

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

## 7. Full-context 2,048-token CPU measurement (2026-12-18)

Batch 1, sequence 2,048, one CPU thread, PyTorch 2.16.0+cpu, 64-token checkpointing (32 chunks):

| Measurement | Result |
|---|---:|
| Forward | 55.303 seconds |
| Backward | 147.476 seconds |
| Forward throughput | 37.03 tokens/s |
| Backward throughput | 13.89 tokens/s |
| Peak RSS after backward | 3,037,753,344 bytes (about 2.83 GiB) |
| Finite trainable gradients | 45 / 45 |
| CI | [50166171324](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50166171324) |

This is the measured full-context forward/backward profile. It does not include an AdamW update at sequence length 2,048. The AdamW step was separately validated at sequence length 2.

One full-context forward/backward took 202.779 seconds. The 1,999,998,976-token baseline requires 976,562 updates at batch 1 and sequence length 2,048. Direct linear multiplication yields about 198.0 million seconds, 2,292 days, or 6.28 years on this single-thread CI CPU. This is a rough projection that excludes optimizer updates, evaluation, saving, and data-loading overhead; a GPU/accelerator throughput and memory profile is required before full-budget execution.

- Full-context AdamW combined peak: not measured.
- GPU throughput/memory: not measured.
- Formal 100M training runs: 0.
- Corpus source approvals: 0/14; assembled corpus bytes: 0.