# AGI-10M Matched Training Protocol v1

**Status:** training protocol and runner added. CI has completed one real optimizer-step smoke for each of the seven candidates; no candidate-specific matched-budget training experiment has been performed.

## 1. Purpose

Compare three exact-budget reference models and four family-native compiled candidates under the same byte corpus, tokenizer, target-token budget, sequence length, optimizer, schedule, seed list, and held-out splits. This is an engineering pilot protocol, not a claim that byte-language-model loss alone establishes general intelligence.

## 2. Candidate matrix

| ID | Model |
|---|---|
| R10 | Low-rank recurrent 10M reference |
| M10 | Episodic-memory recurrent 10M reference |
| T10 | One-block causal Transformer 10M reference |
| F10-TRF-026 | Family-native causal Transformer |
| F10-SSM-001 | Diagonal recurrent SSM reference |
| F10-RWKV-003 | Matrix-state RWKV-inspired variant |\n| F10-LIN-019 | ELU+1 causal linear-attention reference |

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
- scripts/run_agi_10m_matched_matrix.py runs the seven-by-three matrix sequentially to bound RAM and CPU contention, then aggregates validation/test bits-per-byte and throughput across seeds.
- Every report records corpus hash, candidate parameter count, exact tokens processed, optimizer settings, throughput, validation loss, and test loss.
- Validation and test bytes are not used for gradient updates. Every sampled training window starts with the model's default reset state; all candidates use the same 128-byte context-window policy.
- The orchestrator's --dry-run prints all commands and total token requirements without training.

## 6. Promotion gates

1. Confirm all 21 candidate/seed runs use the same corpus hash and exactly 262,144 target bytes each.
2. Inspect loss curves for finite gradients, stable optimization, and decreasing training loss.
3. Compare validation and test bits-per-byte with per-seed dispersion; retain all individual reports.
4. Only after the pipeline is stable, increase the shared token budget and add capability tasks (delayed retrieval, compositional rules, causal interventions, planning, selective abstention) under separate held-out splits.
5. Do not rank an architecture from this short byte-LM pilot alone. It cannot measure tool use, autonomous exploration, self-correction, or cross-task generalization.

## 7. Execution commands

Dry run for the complete 7 candidates × 3 seeds matrix:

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


## 8. CI execution smoke (2026-12-17)

The architecture workflow now validates both matrix dry-run and the actual training path. On commit `2da0885d8dc57856e6dd19390cc0215c236a6b4e`, all three workflows passed:

- Architecture Push: `50022720820`.
- Architecture PR: `50022729825`.
- Foundation PR: `50022729861`.

The architecture workflow completed one real training step for each of R10, M10, T10, F10-TRF-026, F10-SSM-001, F10-RWKV-003, and F10-LIN-019. Each smoke run used a temporary synthetic byte corpus, batch size 1, sequence length 4, and exactly 4 target bytes (one optimizer update), followed by one validation batch and one test batch. This verifies model construction, forward, loss, backward, finite-gradient checks, AdamW update, checkpoint/report serialization, and held-out forward execution for each adapter.

Foundation CI reported **68 passed** in 5.32 seconds and Ruff reported **All checks passed**.

This seven-model one-step smoke is an interface/engineering gate only. It is not the 262,144-byte-per-seed pilot, not a learning-curve result, and not an architecture ranking. The full default matrix remains 7 candidates × 3 seeds × 262,144 target bytes = **5,505,024 target bytes** in total, executed sequentially. Candidate-specific matched-budget training experiment count remains **0**.


## 8. Initialization and smoke calibration gate

All seven candidates use tied byte embeddings initialized from a normal distribution with standard deviation 0.02. The Transformer reference and family Transformer preserve this scale after their outer input normalization by multiplying the normalized embedding stream by 0.02 before entering the residual block. Attention and feed-forward pre-norms still normalize their respective sublayer inputs.

Every single-candidate report records:
- embedding weight standard deviation;
- initial training-logit mean and standard deviation;
- maximum absolute initial logit;
- initial training loss.

The CI smoke gate uses one fixed synthetic byte fixture and requires, for all seven candidates:
- finite initial loss and logits;
- initial loss below 8 nats per target byte;
- maximum absolute initial logit below 8.

This threshold catches gross tied-embedding scale errors; it is not a quality score or convergence guarantee. The actual smoke uses only 4 target bytes and one update per candidate. Formal comparison remains the shared 262,144-byte-per-seed pilot followed by a larger matched token budget and held-out capability suite.


## 9. Linear-attention candidate added to the matched matrix

F10-LIN-019 now has a standalone LinearAttentionFamilyModel adapter in the shared byte-LM trainer. Its registered factors are ELU+1 positive features, 384 feature dimensions, additive recurrent key/value accumulation, no positional mechanism, depth 3, and context 2048. The model uses width 677, FFN width 1,354, tied byte embeddings, and a formula/instantiation target of 10,000,917 trainable parameters.

The runtime carries one key/value accumulator and one key-normalizer per layer. Its expected state is 781,056 float32 values (3,124,224 bytes) per sequence. The compiler tests full-vs-chunked equivalence, causal-prefix invariance, explicit reset, batch isolation, finite gradients, and rejection of unsupported kernel/update/position variants.

The default matched pilot is now **7 candidates × 3 seeds × 262,144 target bytes = 5,505,024 target bytes**. Execution remains sequential to bound CPU and RAM usage. The one-step CI smoke is still only an adapter/initialization gate; formal matched-budget training remains a separate, not-yet-run experiment.


## 13. Corpus staging audit gate (2026-12-17)

A pre-assembly audit has been added at `scripts/audit_corpus_staging.py`, with unit coverage in `tests/test_corpus_staging_audit.py`. It checks each active source's staged JSONL against its declared required fields, record-level license allowlist, required domain label, source identity, and byte quota. It reports missing sources separately from malformed or incomplete staged records. It does not download, approve, or assemble data.

The audit returns `ready_for_assembly_preflight` only when all 14 active sources have sufficient staged bytes, all checked records pass the source-specific checks, the plan has no errors, and all 14 source approvals are present. The current approval manifest remains empty, and no real source shards have been staged. The next corpus work is source-by-source review and staged sample QA; formal training remains blocked on a complete, approved corpus release.
