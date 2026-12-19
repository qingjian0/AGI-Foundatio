# AGI-100M Matched Family Reference Candidates V1

**Status:** four family-native 100M references passed parameter-budget audit, 2,048-token CPU forward/backward, and one full-context AdamW update. No family winner selected; matched-budget training remains unrun.

## 1. Shared comparison contract

All candidates use the same target parameter count (100M), byte vocabulary (256), identity UTF-8 byte tokenizer, tied input/output embeddings, and nominal context length 2,048. The same corpus hash, processed token budget, seeds, optimizer, and evaluation split are required before comparing training quality.

## 2. Parameter-budget results

| Candidate | Family | Formula / instantiated parameters | Error | Core dimensions |
|---|---|---:|---:|---|
| A100-TRF-001 | Transformer | 100,024,704 | +0.024704% | 12 layers, width 832, FFN 3,328, 13 heads × 64 |
| A100-SSM-001 | Diagonal SSM | 99,999,240 | -0.000760% | 12 layers, width 1,940, state dim 128, conv 4 |
| A100-RWKV-001 | RWKV-inspired | 99,999,672 | -0.000328% | 12 layers, width 832, FFN 2,074, 13 heads × 64 |
| A100-LIN-001 | ELU+1 linear attention | 99,971,370 | -0.028630% | 3 layers, width 2,286, features 384, FFN 4,572 |

Formula counts match the actual PyTorch modules constructed on Meta Device. The audit runs from `scripts/audit_agi_100m_family_budgets.py`; Meta construction alone is not runtime evidence.

## 3. Real CPU short-sequence runtime smoke

All four models were run on CPU using PyTorch 2.16.0+cpu, one thread, batch 1, FP32, sequence length 8 for Transformer / SSM / RWKV. The smoke verifies formula and actual parameter count, finite logits/loss, and finite gradients on every trainable tensor.

| Candidate | Forward | Backward | Peak RSS after backward | Finite gradients |
|---|---:|---:|---:|---:|
| Transformer | 0.078 s | 0.210 s | 1.16 GB | 147 / 147 |
| Diagonal SSM | 0.190 s | 0.298 s | 1.35 GB | 147 / 147 |
| RWKV-inspired | 0.340 s | 1.056 s | 1.32 GB | 363 / 363 |

These are length-8 implementation smokes, not a reliable ranking of architecture throughput. They do not measure 2,048-token memory behavior, optimizer-step cost, or training quality.

Evidence: Architecture Push CI [50170057433](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50170057433), commit `6f48acd4bc2e91fad7ea5b8d70b5a3b20d71ce48`. The workflow uploaded per-family JSON reports as artifact [17171170239](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50170057433/artifacts/17171170239).

## 4. Linear-attention extended profile

The ELU+1 reference has additional evidence:

| Profile | Forward | Backward | Peak RSS |
|---|---:|---:|---:|
| Sequence 64 | 2.457 s | 4.507 s | 2.13 GB |
| Sequence 2,048 | 52.739 s | 156.685 s | 3.03 GB |

The sequence-2,048 profile has 45/45 trainable tensors with finite gradients. A separate sequence-2 CPU smoke verified one AdamW update, allocated 799,770,960 bytes of first/second moments, and reached 2,136,674,304 bytes peak RSS. The full-context profile itself did not include an optimizer update.

## 5. Family-specific tradeoffs

### Transformer
Full multi-head causal attention with RoPE and RMSNorm. At context 2,048, one raw FP32 attention-score tensor per layer is 208 MiB at batch 1; complete activation peak is larger and not yet measured for this 100M reference.

### Diagonal SSM
S4-like diagonal state-space reference with fixed time-step parameterization and chunked sequential scan. It is not an exact reproduction of S4, S5, or Mamba. Full-context runtime is not yet measured.

### RWKV-inspired matrix WKV
Input-conditioned time decay, matrix WKV recurrence, squared-ReLU channel mixer, head size 64. This is an RWKV-inspired research implementation, not an exact RWKV-4/5/6/7 reproduction. Full-context runtime is not yet measured.

### ELU+1 linear attention
Causal positive-feature linear attention with vectorized chunk prefix sums and 64-token non-reentrant activation checkpointing. It currently has the only full-context 2,048-token 100M CPU profile.

## 6. Promotion protocol

Do not select a final architecture from parameter count or length-8 smoke timing. Each family requires:
1. full-context forward/backward and peak memory;
2. optimizer-step peak memory at full context;
3. tokens/s on the same accelerator;
4. matched processed-token loss curves and held-out evaluation;
5. at least three seeds and variance.

The current full training budget candidate is 1,999,998,976 byte tokens (~20.0 byte tokens per parameter). The one-thread CPU projection is about 6.28 years before optimizer/evaluation overhead, so a GPU/accelerator throughput profile is required before full-budget execution.

## 7. Current evidence boundary

- Four 100M parameter budgets: solved and Meta-instantiated.
- Four 100M CPU sequence-8 forward/backward smokes: passed.
- Full-context 2,048 CPU forward/backward: all four families passed in CI run 50346209661.
- AdamW one-step smoke: linear attention only, sequence length 2; the four full-context profiles do not include optimizer steps.
- Transformer memory ladder: 256, 512, 1,024, and 2,048 all passed.
- Matched-budget 100M training runs: 0.
- Corpus approvals: 0/14; assembled bytes: 0.
- Family winner: none.


## 8. Extended full-context CI profiles

The architecture workflow now also runs the diagonal SSM and RWKV-inspired 100M references at the shared 2,048-token context, batch 1, FP32, one CPU thread. Each job writes a machine-readable JSON report and uploads it as a CI artifact. The runtime smoke labels a run as full-context only when its sequence length equals the shared context length.

The earlier sentence about Transformer remaining at sequence length 8 is superseded by the 2026-12-18 profile update in Section 9. The full-context profiles still do not establish a final architecture ranking; all families require optimizer-step peak memory, same-accelerator (preferably GPU) measurements, and matched-token training.


## 9. Latest matched full-context profile results — 2026-12-18

Architecture workflow **50346209661** completed successfully on commit `ad94ea6638462a1eba27cc0aaf40b14b1bd5c7fa`. All four isolated jobs passed at batch 1, sequence length 2,048, FP32, one CPU thread, PyTorch 2.16.0+cpu. The Transformer memory ladder also passed all four rungs (256, 512, 1,024, 2,048).

| Family | Parameters | Forward (s) | Backward (s) | Forward tok/s | Backward tok/s | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 100,024,704 | 11.0530 | 17.6150 | 185.29 | 116.26 | 5,853,036,544 B |
| RWKV-inspired | 99,999,672 | 13.1640 | 24.9935 | 155.58 | 81.94 | 4,364,414,976 B |
| Diagonal SSM | 99,999,240 | 16.0365 | 33.2940 | 127.71 | 61.51 | 3,836,809,216 B |
| Linear Attention | 99,971,370 | 69.5804 | 197.1198 | 29.43 | 10.39 | 3,038,674,944 B |

All reported gradient tensors were finite: Transformer 147/147, SSM 147/147, RWKV 363/363, Linear Attention 45/45. The measured process peak RSS includes the Python process and model. All four jobs explicitly report `optimizer_step_included=false` and `formal_training_runs=0`.

### Interpretation

- On this CPU profile, Transformer has the highest forward and backward throughput, followed by RWKV-inspired, diagonal SSM, and Linear Attention.
- Linear Attention has the lowest process peak RSS but is substantially slower at this context length.
- SSM uses less peak RSS than Transformer and RWKV but has lower measured throughput.
- RWKV improves substantially over its former token-wise implementation, but it does not lead the latest 100M CPU profile.
- These are isolated GitHub-hosted CPU jobs, not a controlled multi-GPU benchmark. Small runner-to-runner variation remains possible. Do not turn this table into a final model-selection result.

The latest JSON artifacts supersede earlier pending-profile statements and earlier timing snapshots in this document. The historical sequence-64 and prior-run measurements remain historical and must not be averaged with this 2,048-token run.

### Next measurement gate

1. Add full-context optimizer-step profiling for all four families, recording optimizer state bytes, post-step parameter delta, finite parameters, and peak RSS.
2. Run all four candidates on the same accelerator with fixed software, device, threads, precision, batch, and context.
3. Compare matched-token loss curves and held-out evaluations across at least three seeds before promotion.
4. Keep formal training-run count at zero until a documented matched-budget training experiment actually completes.

Evidence:
- [100M full-context profile Run 50346209661](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50346209661)
- [Foundation validation Run 50346209314](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50346209314)
- [10M architecture validation Run 50346209453](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50346209453)
- [Fix commit ad94ea6](https://github.com/qingjian0/AGI-Foundatio/commit/ad94ea6638462a1eba27cc0aaf40b14b1bd5c7fa)


## Cross-branch tokenizer contract boundary — 2026-12-19

This four-family profile set belongs to the **256-entry UTF-8 byte-token track**. It must not be treated as a direct profile of the PR #30 AGI100MLM baseline, whose default LMConfig uses vocabulary 16,384 and whose tokenizer/encoder/counting tools use SentencePiece pieces plus document EOS. The PR #30 acquisition snapshot is therefore not a byte-token count.

The separate 129,600-parameter Foundation lane's scripts/train_byte_lm.py is also not the 100M SentencePiece pretrain_lm100m.py entrypoint.

Before selecting a final AGI-100M baseline across both branches, use the same frozen documents and compare the tokenizer tracks on held-out bits-per-byte, sequence-length distribution, parameter overhead, compute throughput, and downstream tasks; then recalculate the exact training-token budget using the selected tokenizer. See AGI-100M-TRAINING-CONTRACT-RECONCILIATION-2026-12-19.md for the full branch-by-branch mapping.


## 10. Full-context AdamW optimizer-step gate — 2026-12-19

The previous full-context profiles measured forward/backward only. They did not include the optimizer's lazily allocated first/second moments, so their peak RSS values cannot be used as the training-step memory budget.

A separate four-family workflow, .github/workflows/agi-100m-family-optimizer-step.yml, now measures one synthetic next-byte update at the shared 2,048-token context:

- Candidate references: Transformer, diagonal SSM, RWKV-inspired, and Linear Attention.
- CPU, batch 1, FP32, one thread; AdamW with learning rate 3e-4, betas (0.9, 0.95), weight decay 0.1, foreach disabled.
- The report separates forward, backward, and optimizer-step time.
- It records model parameter bytes, gradient bytes, AdamW state bytes by key, optimizer-state finiteness, a sampled parameter update check, and process peak RSS before and after the step.
- Each family runs in a separate process. Workflow concurrency is limited to two jobs to reduce simultaneous memory pressure.

This is a single synthetic engineering update, not a matched-token training result. Formal 100M training runs remain 0. The gate will determine whether each family can complete a genuine full-context optimizer step within the available runner memory. If a job is cancelled or is terminated by memory pressure, report it distinctly from a model/test assertion failure.

Evidence from prior full-context forward/backward Run 50346209661 remains unchanged. The optimizer-step run must be inspected independently before comparing full training-step memory or promoting a family.

## 8. Full-context AdamW update results — 2026-12-19

Run 50356797726 completed all four jobs successfully at commit `abca5ca`. Each candidate ran on CPU, PyTorch 2.16.0+cpu, one thread, batch 1, FP32, sequence length 2,048, using AdamW (lr 3e-4, betas 0.9/0.95, weight decay 0.1, foreach disabled). Every model produced finite gradients, finite optimizer state, and a changed parameter probe.

| Candidate | Forward | Backward | AdamW step | Total | Peak RSS after step | AdamW state bytes |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 13.774 s | 20.491 s | 0.374 s | 34.639 s | 5.919 GB | 800,198,220 |
| Diagonal SSM | 11.832 s | 26.258 s | 0.204 s | 38.294 s | 3.780 GB | 799,994,508 |
| RWKV-inspired | 8.290 s | 17.602 s | 0.150 s | 26.042 s | 4.355 GB | 799,998,828 |
| Linear Attention | 57.743 s | 166.665 s | 0.781 s | 225.188 s | 3.020 GB | 799,771,140 |

Interpretation: RWKV has the shortest measured single-update wall time in this CPU setup; Linear Attention has the lowest peak RSS but is substantially slower; Transformer has the highest peak RSS; SSM is the middle ground on memory and update time. These are engineering measurements on one CPU runner, not accelerator throughput rankings or learning-quality rankings.

The independent full-context forward/backward run 50356797755 also passed all four jobs. The Transformer memory ladder passed at 256, 512, 1,024, and 2,048 tokens. The 2,048-token forward/backward-only peak RSS values were approximately 5.853 GB (Transformer), 3.562 GB (SSM), 4.371 GB (RWKV), and 3.039 GB (Linear Attention).

## 9. Evidence boundary and next gate

- Four 100M family references: parameter budget and formula/instantiation checks passed.
- Four 100M family references: 2,048-token CPU forward/backward passed.
- Four 100M family references: one full-context AdamW update passed, including optimizer-state allocation and post-step parameter checks.
- Formal training runs: 0. Matched corpus/token budget, validation protocol, multi-seed learning curves, and accelerator throughput comparison remain unrun.
- The separate 10M architecture audit still has 1,000 registry entries across 25 families, but only four selected family-native compilers/runtime validations. The factor grid is not matched across families (0 shared vectors); 1,000 candidates are not individually implemented or trained.

Primary evidence: [AdamW workflow run 50356797726](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50356797726), [full-context profile run 50356797755](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50356797755), [10M audit run 50356797559](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50356797559).