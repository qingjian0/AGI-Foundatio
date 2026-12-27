# Reference-order CPU adjoint: opt-in training entrypoint

Exact native ANC grouped-tanh CPU first-order reference-order adjoint from
`d2977b228a2f4aad481924197774bf98a00dc9b3` is now selectable in the existing
approved-corpus training CLI via `--anc-reference-order-adjoint`.
It is CPU float32 only in this trainer, rejects linear-attention and simultaneous
tree/Newton modes, and is not enabled by default. CUDA and CPU autocast are
not newly supported by this training CLI. Production data approval requirements,
model architecture, parameter count, optimizer defaults and reference scheme
remain unchanged.

The checkpoint contract records `adjoint=reference_order_cpu_v1`; mismatched
legacy serial/tree/Newton resume requests fail before any optimizer update.
The independent checkpoint evaluator recognizes the explicit backend and rejects
incompatible precision; it still uses the exact reference forward.
Old serial checkpoints retain their original contract without an adjoint field.
The dry run validates the selected device/configuration and reports the opt-in
contract without training or claiming formal corpus approval.

Tests cover actual small ANC forward/backward/AdamW with synthetic-only approval
fixtures, same-plan legacy and new backend exact model/optimizer/RNG/loss/BPB,
hard process exit after step 2 and continuation to step 4, both directions of
mismatched backend resume, invalid mode/device/precision, and read-only evaluation
binding. No fixture approvals or weights are published as real data.
The non-formal pinned-text study script imports the same trainer builder and
optimizer, without creating or substituting any formal release evidence.

## Reproduction

Fetch the four exact open-source documentation revisions recorded in
`experiments/architecture-search/anc-reference-order-trainer-study-pins.json`
under their named file labels, respecting their licenses. Run from repository
root with `PYTHONPATH=src` and PyTorch 2.6 CPU:

```sh
python -m scripts.study_anc_reference_order_trainer serial --data-dir /path/to/pinned-docs --pins experiments/architecture-search/anc-reference-order-trainer-study-pins.json --out serial.json
python -m scripts.study_anc_reference_order_trainer reference_order --data-dir /path/to/pinned-docs --pins experiments/architecture-search/anc-reference-order-trainer-study-pins.json --out reference_order.json
```

This study has fixed initial seed, six nonoverlapping 1,024-byte target windows
with 32-gram train/heldout exclusion, two verification documents, FP32 CPU,
two threads, 128-token activation checkpoint chunks, standard trainer
AdamW parameter groups and gradient clipping. Hash every post-clip gradient and
final model/optimizer/RNG tensor. Timed training throughput excludes evaluation,
hashing, checkpoint I/O and process startup. RSS is a measured process peak,
not GPU VRAM. No formal training or natural-language capability claim.

## Actual results (2026-12-24)

48 targeted test cases passed locally (includes existing release/evaluator
and adjoint regressions), actual full-manifest CLI meta dry run identified
99,807,776 parameters, six requested updates, and training_started=false.

| FP32 CPU | serial | reference-order opt-in |
|---|---:|---:|
| Actual updates | 6 | 6 |
| Processed target bytes | 6,144 | 6,144 |
| Training byte/s |119.628|131.198|
| Peak RSS GiB |2.3131|2.2846|
| Julia heldout BPB |4.647909|4.647909|
| Rust heldout BPB |4.769836|4.769836|

Starting BPB 8.712969 / 8.679351; same seed and exactly matched windows.
All 47 post-clip gradient hashes at each of six updates and loss/norm/LR
are identical, as are final 47 model tensors, 141 optimizer tensors and RNG.
12 actual full-model optimizer updates in total, 12,288 target-byte uses
(6,144 distinct positions per arm). +9.671% throughput, -1.233% RSS;
**does not pass the pre-existing 10% speed gate**. The opt-in integration
is supported by exact correctness and prior longer BF16 study, not a new
default promotion. Hardware-specific FP32 evidence is modest; no GPU test,
no approved release, no formal pretraining.

Run `scripts/summarize_anc_reference_order_trainer.py serial.json reference_order.json --out report.json`
to verify hashes, matched ledger, losses and thresholds. Raw per-tensor
hash evidence and local logs are archived separately.
