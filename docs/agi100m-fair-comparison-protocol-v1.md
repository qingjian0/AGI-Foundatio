# AGI-100M fair comparison protocol v1

## Purpose

Keep the 100M architecture-family screen reproducible while preventing byte-token and subword-token results from being mixed into one leaderboard. This protocol is a comparison contract, not a claim that any candidate has won.

## Current evidence boundary

- The matched-family reference on PR #47 uses `identity_utf8_byte_v1`, vocabulary size 256, tied input/output embeddings, context length 2048, and a candidate 1,999,998,976-byte-token budget.
- The PR #30 base Transformer config uses SentencePiece vocabulary candidates 16,384 / 24,576 / 32,768.
- These are distinct experiment tracks. A loss, token count, throughput, or parameter count from one track must not be ranked directly against the other.
- PR #47's four 100M family references are parameter-matched only under the 256-symbol byte vocabulary. The current family-profile workflow is a runtime screen, not matched pretraining.

## Why the tokenizer changes the model size

All four PR #47 reference models use a tied embedding/output matrix of shape `[vocabulary_size, hidden_width]`. Changing only the vocabulary from 256 to 16,384 adds exactly `(16,384 - 256) * hidden_width` trainable parameters. The following values are arithmetic deltas from the checked-in 256-vocabulary references; they are not instantiated SentencePiece model measurements.

| Candidate | Width | 256-vocab reference params | Added params at 16,384 | New arithmetic total |
|---|---:|---:|---:|---:|
| A100-TRF-001 | 832 | 100,024,704 | 13,418,496 | 113,443,200 |
| A100-SSM-001 | 1,940 | 99,999,240 | 31,288,320 | 131,287,560 |
| A100-RWKV-001 | 832 | 99,999,672 | 13,418,496 | 113,418,168 |
| A100-LIN-001 | 2,286 | 99,971,370 | 36,868,608 | 136,839,978 |

Therefore the existing four references cannot be relabeled as 100M SentencePiece models. If a subword vocabulary is selected, solve each architecture's dimensions again against the same parameter target, instantiate it, and record the actual trainable parameter count before benchmarking.

## Required experiment stages

### Stage A — byte-controlled architecture screen

1. Pin one corpus release SHA-256, train/validation/test split manifests, UTF-8 decoding policy, and document deduplication version.
2. Use `identity_utf8_byte_v1` (256 symbols), context 2048, and the same byte windows for all family candidates.
3. Match the parameter target, optimizer, schedule, precision, batch/accumulation, seed set, processed-byte budget, and evaluation windows. Record both processed bytes and byte tokens.
4. Run at least three paired seeds (17, 29, 43). Report validation bits/byte against processed bytes, held-out source/category metrics, wall time, tokens/second, peak memory, optimizer-step memory, and seed variance.
5. Treat full-context runtime profiles as engineering measurements only. No family is promoted from a forward/backward smoke test.

### Stage B — tokenizer comparison on the same documents

1. Train candidate SentencePiece models (16K, 24K, 32K) from the exact same approved training split only.
2. Hash each tokenizer model and the exact input split.
3. Report UTF-8 bytes/token, characters/token, token count, p50/p90/p95 sequence lengths, unknown-token rate, byte-fallback rate, and document truncation rate at context 2048.
4. Keep validation/test documents out of tokenizer training.
5. Select a tokenizer using compression, coverage, sequence-length, and downstream validation evidence together; bytes/token alone is not a quality metric.

### Stage C — parameter-matched subword re-solve

1. Freeze the selected tokenizer model SHA-256 and vocabulary size.
2. Re-solve each retained architecture to the same target parameter count, counting tied embeddings exactly once.
3. Instantiate every resolved model and compare formula counts with actual trainable tensor counts.
4. Repeat matched multi-seed training. Report both fixed processed-UTF-8-byte and fixed-compute views so tokenizer efficiency is not confused with extra training compute.
5. Promote only from held-out evaluation with confidence intervals and reproducible manifests.

## Promotion gate

No architecture or tokenizer winner is declared until the relevant stage has:
- immutable corpus, split, tokenizer, config, and code hashes;
- exact instantiated parameter counts within the declared tolerance;
- at least three paired seeds;
- held-out source/category evaluation;
- validation bits/byte and token/byte accounting;
- same-device throughput, peak memory, and optimizer-step measurements;
- confidence intervals and complete run artifacts.

## Current decision

Keep PR #47's 256-byte-vocabulary family matrix as the controlled architecture-screen track. Keep PR #30's SentencePiece candidates as a separate tokenizer/model track. Do not merge their loss curves or parameter rankings. After Stage A and Stage B produce evidence, build a new parameter-matched subword matrix rather than changing the vocabulary of the existing references in place.

Status: `protocol_defined_evidence_pending`.
