# AGI-100M Matched Family Reference Candidates V1

**Status:** four family-native 100M parameter budgets solved and Meta Device instantiated; only linear-attention currently has a full-context CPU runtime profile. No family winner selected.

## 1. Shared comparison contract

All candidates use the same target parameter count (100M), byte vocabulary (256), identity UTF-8 byte tokenizer, tied input/output embeddings, and nominal context length 2,048. This isolates architecture-family differences in a common parameter budget. The exact training corpus, processed token budget, seeds, optimizer, and evaluation split must also be identical before making quality comparisons.

## 2. Parameter-budget results

| Candidate | Family | Formula / instantiated parameters | Error | Core dimensions |
|---|---|---:|---:|---|
| A100-TRF-001 | Transformer | 100,024,704 | +0.024704% | 12 layers, width 832, FFN 3,328, 13 heads × 64 |
| A100-SSM-001 | Diagonal SSM | 99,999,240 | -0.000760% | 12 layers, width 1,940, state dim 128, conv 4 |
| A100-RWKV-001 | RWKV-inspired | 99,999,672 | -0.000328% | 12 layers, width 832, FFN 2,074, 13 heads × 64 |
| A100-LIN-001 | ELU+1 linear attention | 99,971,370 | -0.028630% | 3 layers, width 2,286, features 384, FFN 4,572 |

The counts are derived from family-specific parameter formulas and are checked against the actual PyTorch modules instantiated on the Meta Device. The audit runs from `scripts/audit_agi_100m_family_budgets.py`. Meta instantiation validates dimensions and parameter count; it is not a real tensor allocation, forward/backward test, throughput benchmark, or training run.

## 3. Family-specific tradeoffs to measure

### Transformer
Full multi-head causal attention with RoPE and RMSNorm. At context 2,048, its raw FP32 attention-score tensor has 13 × 2,048 × 2,048 elements, or 208 MiB per layer at batch 1. The full attention activation peak is larger and has not been measured at 100M. It is the dense-attention control.

### Diagonal SSM
S4-like diagonal state-space reference with fixed time-step parameterization and chunked sequential scan. It is not an exact reproduction of S4, S5, or Mamba. The 100M reference is parameter-budget solved but has no 100M runtime measurements.

### RWKV-inspired matrix WKV
Input-conditioned time decay, matrix WKV recurrence, squared-ReLU channel mixer, head size 64. This is an RWKV-inspired research implementation, not an exact RWKV-4/5/6/7 reproduction. The calculated recurrent state is 658,944 FP32 elements (2,635,776 bytes) per sequence. No 100M runtime measurements have been run.

### ELU+1 linear attention
Causal positive-feature linear attention with vectorized chunk prefix sums and 64-token non-reentrant activation checkpointing. It currently has the strongest runtime evidence: full 2,048-token CPU forward/backward passed at 55.303 s / 147.476 s and 2.83 GiB process peak RSS. A separate two-token AdamW optimizer-step smoke also passed.

## 4. Promotion protocol

Do not select the final 100M architecture from parameter count alone. For each candidate, measure:
1. real CPU/GPU instantiation and exact parameter count;
2. full-context forward/backward latency and peak RSS/VRAM;
3. one full-context optimizer step and peak optimizer-state memory;
4. tokens/second on the same accelerator;
5. validation bits-per-byte at matched processed-token checkpoints;
6. held-out source/category generalization;
7. at least three seeds and variance.

The training entry uses an explicit token budget. The current candidate full baseline is 1,999,998,976 byte tokens (~20.0 byte tokens per parameter), but the measured one-thread CPU projection is about 6.28 years before optimizer/evaluation overhead. The full-budget baseline therefore needs GPU benchmarking before launch.

## 5. Current evidence boundary

- Four 100M family budgets: solved and Meta-instantiated.
- Full-context 100M forward/backward: linear attention only.
- 100M optimizer-step smoke: linear attention only, sequence length 2.
- Transformer / SSM / RWKV 100M runtime: not yet tested.
- Matched-budget 100M training: 0 runs.
- Corpus approvals: 0/14; assembled bytes: 0.
- Family winner: none.
