# AGI-100M Native Training Entry V1

**Status:** trainer implemented with an approved-release gate; CI dry-run pending. No 100M formal training run has started.

## 1. Entry point

Run `scripts/train_agi_100m_linear_attention.py`.

The trainer reads the locked architecture from `experiments/architecture-search/agi-100m-linear-attention-reference-v1.json`, instantiates the 99,971,370-parameter linear-attention reference, and uses the repository's read-only mmap byte-window sampler. It does not load a multi-gigabyte corpus into Python memory.

Default training configuration:

| Setting | Default |
|---|---:|
| Target token budget per seed | 262,144 bytes |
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

The exact update count is derived from the byte budget; partial final updates are rejected. Other seeds and budgets are explicit CLI arguments.

## 2. Approved corpus release gate

A real run requires `--corpus-manifest`. Before model training, the script verifies:

1. release status is `prepared`;
2. corpus and release manifest both declare exactly 2,000,000,000 bytes;
3. all 14 active source approval IDs are present and unique;
4. corpus SHA-256 matches the release manifest.

The model trainer therefore cannot consume the current uncollected plan or a synthetic CI fixture as a formal run. `--dry-run` is the only mode that bypasses the release approval gate; it validates the model's meta-device parameter count, split sizes, and exact token-budget arithmetic without training.

## 3. Reproducibility and outputs

Each run records:
- model manifest and exact instantiated parameter count;
- corpus release hash and source approval IDs;
- seed, batch, context, gradient accumulation, optimizer, schedule, precision, and device;
- exact tokens processed, updates, training loss, validation/test bits-per-byte, throughput, and peak memory.

The final model and AdamW optimizer state are saved atomically with the run configuration. The JSON report is written atomically beside the checkpoint.

## 4. Evidence boundary

- 100M model CPU short-sequence forward/backward: passed.
- One real AdamW update: separate CI smoke gate; status tracked by its workflow report.
- Trainer implementation: committed; validation is pending CI.
- Approved 2B corpus: not available yet; 0/14 active sources approved.
- Formal 100M training runs: 0.
- Architecture winner: none.

A trainer entry point is infrastructure, not evidence of learned capability or successful convergence.
