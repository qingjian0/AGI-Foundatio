# AGI-100M Matched Family Reference Candidates V1

**Status:** four family-native 100M references passed parameter-budget audit and short-sequence CPU forward/backward smoke. Only linear attention has a measured full-context CPU profile and separate AdamW step. No family winner selected.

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
- Full-context 2,048 CPU forward/backward: linear attention only.
- AdamW one-step smoke: linear attention only, sequence length 2.
- Transformer / SSM / RWKV full-context profile: pending.
- Matched-budget 100M training runs: 0.
- Corpus approvals: 0/14; assembled bytes: 0.
- Family winner: none.


## 8. Extended full-context CI profiles

The architecture workflow now also runs the diagonal SSM and RWKV-inspired 100M references at the shared 2,048-token context, batch 1, FP32, one CPU thread. Each job writes a machine-readable JSON report and uploads it as a CI artifact. The runtime smoke labels a run as full-context only when its sequence length equals the shared context length.

These profiles close the previous sequence-length mismatch for SSM and RWKV at the CPU implementation level. They do not establish a family ranking: Transformer remains at sequence length 8 pending a memory-feasibility profile, and all families still require same-accelerator measurements, optimizer-step peak memory, and matched-token training.
