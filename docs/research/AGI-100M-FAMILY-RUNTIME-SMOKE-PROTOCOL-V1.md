# AGI-100M Family Runtime Smoke Protocol V1

**Status:** CI protocol added; Transformer, diagonal SSM, and RWKV-inspired 100M CPU short-sequence forward/backward results pending.

Each family is launched in its own process to avoid one model's allocator peak carrying into the next measurement. The smoke uses batch 1, sequence length 8, one CPU thread, FP32, and checks:
- formula parameter count equals actual instantiated parameter count;
- logits shape is [1, 8, 256] and all logits are finite;
- cross-entropy loss is finite;
- every trainable tensor receives a finite gradient;
- initialization, forward/backward times, tokens/s, and process peak RSS are recorded.

This is an implementation/runtime smoke only. It is not a full-context benchmark, optimizer step, matched-budget training, or architecture selection. The current workflow runs all three non-linear-attention families and uploads one JSON report per family.
