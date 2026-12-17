# AGI-10M Matched Training Protocol v1

**Status:** training protocol and runner added; no AGI-10M candidate-specific training run has been performed.

## 1. Purpose

Compare three exact-budget reference models and three family-native compiled candidates under the same byte corpus, tokenizer, target-token budget, sequence length, optimizer, schedule, seed list, and held-out splits. This is an engineering pilot protocol, not a claim that byte-language-model loss alone establishes general intelligence.

## 2. Candidate matrix

| ID | Model |
|---|---|
| R10 | Low-rank recurrent 10M reference |
| M10 | Episodic-memory recurrent 10M reference |
| T10 | One-block causal Transformer 10M reference |
| F10-TRF-026 | Family-native causal Transformer |
| F10-SSM-001 | Diagonal recurrent SSM reference |
| F10-RWKV-003 | Matrix-state RWKV-inspired variant |

All candidates must remain within 10M ±1% trainable parameters. Their parameter formulas and instantiated PyTorch counts have passed compiler CI.

## 3. Data contract

- Input is one local UTF-8 corpus file, consumed as its raw byte stream.
- Tokenizer is identity UTF-8 bytes (vocabulary 256); no tokenizer training or candidate-specific tokenization.
- The trainer uses read-only memory mapping and samples byte windows on demand; it does not load the full corpus into a Python list or tensor.
- Splits are contiguous and deterministic: first 90% train, next 5% validation, final 5% test. No sampled window may cross a split boundary.
- The orchestrator hashes the complete corpus and requires every run to have the same SHA-256 and exact target-token count.
- The corpus itself is not copied into the repository or uploaded by the trainer.

## 4. Shared training recipe (v1 pilot defaults)

| Setting | Value |
|---|---|
| Token budget | 262,144 target bytes per candidate per seed |
| Batch size | 2 |
| Sequence length | 128 bytes |
| Steps | 1,024 |
| Seeds | 17, 29, 43 |
| Optimizer | AdamW |
| Betas / epsilon | (0.9, 0.95) / 1e-8 |
| Learning rate | 3e-4 |
| Weight decay | 0.1 for tensors with rank ≥2; 0 for vectors |
| Schedule | 2% linear warmup, cosine decay to 10% |
| Gradient clipping | global norm 1.0 |
| Precision | float32 |
| CPU threads | 3 by default |
| Validation / test | 16 fixed batches per split |

The token budget must be divisible by batch size × sequence length. The 262,144-byte setting is an initial pipeline/optimization pilot, not a final benchmark budget or a compute-optimality claim.

## 5. Execution and evidence

- scripts/train_agi_10m_candidate.py runs one candidate/seed and saves a checkpoint plus machine-readable report.
- scripts/run_agi_10m_matched_matrix.py runs the six-by-three matrix sequentially to bound RAM and CPU contention, then aggregates validation/test bits-per-byte and throughput across seeds.
- Every report records corpus hash, candidate parameter count, exact tokens processed, optimizer settings, throughput, validation loss, and test loss.
- Validation and test bytes are not used for gradient updates. Every sampled training window starts with the model's default reset state; all candidates use the same 128-byte context-window policy.
- The orchestrator's --dry-run prints all commands and total token requirements without training.

## 6. Promotion gates

1. Confirm all 18 candidate/seed runs use the same corpus hash and exactly 262,144 target bytes each.
2. Inspect loss curves for finite gradients, stable optimization, and decreasing training loss.
3. Compare validation and test bits-per-byte with per-seed dispersion; retain all individual reports.
4. Only after the pipeline is stable, increase the shared token budget and add capability tasks (delayed retrieval, compositional rules, causal interventions, planning, selective abstention) under separate held-out splits.
5. Do not rank an architecture from this short byte-LM pilot alone. It cannot measure tool use, autonomous exploration, self-correction, or cross-task generalization.

## 7. Execution commands

Dry run for the complete 6 candidates × 3 seeds matrix:

~~~bash
python scripts/run_agi_10m_matched_matrix.py --corpus /path/to/corpus.txt --dry-run
~~~

Run the pilot:

~~~bash
python scripts/run_agi_10m_matched_matrix.py --corpus /path/to/corpus.txt
~~~

Train one candidate/seed for diagnosis:

~~~bash
python scripts/train_agi_10m_candidate.py --candidate F10-RWKV-003 --corpus /path/to/corpus.txt --seed 17
~~~
