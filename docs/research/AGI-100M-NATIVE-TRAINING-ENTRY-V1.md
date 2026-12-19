# AGI-100M Native Training Entry V1

**Status:** approved-release-gated trainer implemented; dry-run and release-gate tests are being added to CI. No 100M formal training run has started.

## 1. Entry point

Run `scripts/train_agi_100m_linear_attention.py`.

The trainer reads the locked architecture from `experiments/architecture-search/agi-100m-linear-attention-reference-v1.json`, instantiates the 99,971,370-parameter linear-attention reference, and streams random byte windows from the corpus using the repository's read-only mmap sampler. It does not load the multi-gigabyte corpus into Python objects.

Default training configuration:

| Setting | Default |
|---|---:|
| Target token budget per seed | Must be explicitly supplied with `--token-budget` |
| Batch size | 1 |
| Sequence length | 2,048 |
| Gradient accumulation | 1 |
| Optimizer | AdamW, betas (0.9, 0.95) |
| Learning rate | 1e-4 |
| Weight decay | 0.1 on matrix parameters |
| Gradient clip | 1.0 |
| Activation checkpoint | 64 tokens |
| Precision | FP32 |
| Seed | 17 |
| Validation/test | 4 batches each |

The exact update count is derived from the explicitly supplied byte-token budget; partial final updates are rejected. For pipeline smoke pass `--token-budget 262144`. The current full pretraining baseline is `--token-budget 1999998976` (976,562 updates at batch 1 and sequence length 2,048). The CLI has no implicit smoke-sized default.

## 2. Approved corpus release gate

Every real run requires `--corpus-manifest`. Before allocating the model for training, the script checks:

1. release status is `prepared` and the corpus is exactly 2,000,000,000 bytes;
2. release registry and mixture versions match the current pinned repository files;
3. the release contains exactly the 14 source IDs active in the current mixture;
4. every source has its exact byte quota, category, dataset ID, public-access marker, and pinned revision;
5. current approvals-v1.json contains an approved decision and reviewer, review time, license basis, permitted use, and matching approval ID for every active source;
6. all release approval IDs match the current per-source approval records;
7. the corpus SHA-256 matches the release manifest.

A synthetic CI file cannot pass the formal release gate. `--dry-run` is the only mode that skips the release approval gate; it validates meta-device model parameter count, 90/5/5 byte split sizes, and exact update-budget arithmetic without training.

## 3. Training and reproducibility

Training uses the project's byte-level identity tokenizer, AdamW, linear warmup plus cosine decay, gradient clipping, deterministic seeds, gradient accumulation, and 64-token activation checkpointing by default. FP32 is the default; CUDA BF16/FP16 can be selected explicitly.

Each report records the locked model manifest, corpus hash and approval IDs, seed, byte budget, batch/context, accumulation, optimizer/schedule, precision/device, exact updates and tokens, train loss, validation/test bits-per-byte, throughput, and peak memory.

The checkpoint stores model weights, AdamW state, corpus hash, seed, completed updates, and the exact training configuration. Model checkpoints and JSON reports are written atomically.

## 4. Evidence boundary

- 100M CPU forward/backward at sequence length 2,048: passed; peak RSS 2.83 GiB.
- One real AdamW optimizer update on 100M CPU model: passed; 799,770,960 bytes of Adam moments allocated.
- Formal 2B corpus release: not yet available; 0/14 source approvals.
- Formal 100M training runs: 0.
- Architecture winner: none.

A working training entry point is infrastructure, not evidence of convergence or learned AGI capability.
