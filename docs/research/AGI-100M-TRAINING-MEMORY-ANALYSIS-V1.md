# AGI-100M Training Memory Analysis V1

**Status:** 100M CPU forward/backward smoke passed at sequence length 2; long-context training memory still requires profiling.

## 1. Verified runtime baseline

The 100M reference was instantiated on CPU with PyTorch 2.16.0 and executed at batch 1, sequence length 2.

| Measurement | Result |
|---|---:|
| Trainable parameters | 99,971,370 |
| FP32 parameters | 399,885,480 bytes |
| FP32 gradients | 399,885,480 bytes |
| Trainable tensors with finite gradients | 45 / 45 |
| Process peak RSS after backward | 1,333,420,032 bytes |
| Forward / backward | 0.085 s / 0.616 s |

This is one forward/backward smoke test. No optimizer state was allocated and no optimizer step or training run occurred.

## 2. Why inference-state memory is not training activation memory

The recurrent inference state is:

- 2,634,624 FP32 elements per sequence across all three layers;
- 10,538,496 bytes (about 10.06 MiB) per sequence.

The eager token-by-token implementation computes a new accumulator at every position and uses that prefix accumulator to produce the current output. Autograd may retain each prefix accumulator for the query-side backward calculation. A first-order sequence-scaling estimate is:

`10,538,496 bytes × 2,048 positions = 21,582,839,808 bytes ≈ 20.10 GiB`

This is an analytical activation-memory planning estimate, not a measured 2,048-token peak. Actual retained tensors depend on the PyTorch graph and kernels; a full-context profile is still required.

## 3. Chunked activation checkpointing

The model now uses non-reentrant activation checkpointing in 64-token chunks during gradient-enabled training. Each checkpoint replays a chunk during backward instead of retaining every internal per-token accumulator.

For the configured 2,048-token context:

- checkpoint chunks: 32;
- aggregate recurrent boundary state per sequence: 10,538,496 bytes;
- recurrent boundary-state storage across 32 chunks: 337,231,872 bytes (about 321.5 MiB).

This boundary figure excludes checkpointed hidden-chunk inputs, normal activations outside the checkpoint, gradients, optimizer state, temporary buffers, and allocator overhead. It is not a complete peak-memory estimate.

The implementation preserves the same per-token recurrence and supports disabling checkpointing with `activation_checkpoint_chunk_size=None`. A regression test compares eager and checkpointed logits and parameter gradients.

## 4. Next promotion gates

1. Re-run the 100M CPU forward/backward smoke through the checkpointed path.
2. Profile batch 1 at sequence lengths 8, 64, 256, and 2,048; record peak RSS and throughput.
3. Add a real optimizer-step smoke and measure AdamW state allocation.
4. Validate long-context numerical stability and chunk-boundary equivalence.
5. Only then finalize the 100M training memory budget and start matched-budget training after corpus approvals and assembly.

## 5. Evidence boundary

- Exact parameter count: verified by real CPU instantiation.
- Two-token forward/backward: verified on CPU.
- Checkpoint equivalence: covered by regression tests; CI validation pending for this commit.
- Context-2,048 training memory: not yet measured.
- AdamW update / formal training: not run.
- Architecture promotion: not approved.
