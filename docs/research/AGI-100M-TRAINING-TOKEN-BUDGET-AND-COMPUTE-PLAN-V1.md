# AGI-100M Training Token Budget and Compute Plan V1

**Status:** budget recommendation locked as a research baseline; no formal 100M run has started.

## 1. Parameter and token baseline

The reference model has 99,971,370 instantiated trainable parameters. The current corpus plan targets 2,000,000,000 UTF-8 bytes, and the model uses an identity UTF-8 byte tokenizer, so one byte maps to one training token.

A useful initial compute-optimal reference is approximately 20 training tokens per parameter. The Chinchilla study found near-equal scaling of parameter count and training-token count under a fixed compute budget and demonstrated a 70B model trained on 1.4T tokens. Applied as a first-pass planning ratio, a 99,971,370-parameter model maps to approximately 1.999B byte tokens.

This is a starting point, not a universal law. Byte tokens are not information-equivalent to common BPE tokens, and the optimal budget changes with tokenizer, data quality, batch size, learning-rate schedule, model architecture, and inference-cost objective. The project must fit its own loss-versus-compute curves before claiming compute optimality.

References:
- Hoffmann et al., *Training Compute-Optimal Large Language Models*, NeurIPS 2022: https://proceedings.neurips.cc/paper_files/paper/2022/file/c1e2faff6f588870935f114ebe04a3e5-Paper-Conference.pdf
- Shuai et al., *Scaling Law for Language Models Training Considering Batch Size*, 2024: https://arxiv.org/abs/2412.01505
- Sardana et al., *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*, ICML 2024: https://proceedings.mlr.press/v235/sardana24a.html

## 2. Budget tiers

| Tier | Processed byte tokens | Approx. tokens / parameter | Purpose |
|---|---:|---:|---|
| Pipeline smoke | 262,144 | 0.00262 | Validate sampler, optimizer, checkpoint, report, and validation path |
| Small-scale curve point | 16,777,216 | 0.168 | Early loss and stability check |
| Mid-scale curve point | 268,435,456 | 2.686 | Compare learning-rate and data-mixture choices |
| Full pretraining baseline | 1,999,998,976 | 20.0057 | Main 100M training-budget reference |

The full-pretraining budget is divisible by the default 2,048-token sequence length and corresponds to 976,562 optimizer updates at batch size 1 and gradient accumulation 1. It is 1,024 byte tokens below the 2B-byte corpus target solely to preserve exact full-sequence update accounting.

The 262,144-token amount is an engineering smoke budget only. It is about 0.0026 tokens per parameter and must not be described as a meaningful pretraining run or model-quality evaluation.

## 3. Sampling semantics

The trainer samples random windows from the 90% training split of the prepared corpus. A token budget counts processed token occurrences, not guaranteed unique bytes or a deterministic full pass over every record. Therefore, 2B processed byte tokens are a 2B-token training budget, not a guarantee that every byte in the 2B-byte release is seen exactly once.

Every report must include:
- actual processed tokens and optimizer updates;
- corpus release SHA-256 and approval IDs;
- seed, batch size, context, gradient accumulation, precision, optimizer, and schedule;
- training loss and held-out validation/test bits-per-byte;
- throughput and peak memory.

## 4. Required budget curve before promotion

At least three seeds should be used for any architecture-level comparison. A small pilot should compare multiple token budgets under identical data hash, tokenizer, optimizer, batch schedule, context, and evaluation splits. Compare validation loss against both processed tokens and estimated training FLOPs. Keep a held-out source/category evaluation separate from the training mixture.

A single 2B-token run is not sufficient evidence for the claimed same-parameter top-20% target. Promotion requires reproducible loss curves and held-out capability measurements against matched 100M baselines.

## 5. Compute and hardware notes

The 64-token full-chunk CPU profile currently reports:
- forward 2.617 seconds;
- backward 4.841 seconds;
- forward throughput 24.46 tokens/s;
- backward throughput 13.22 tokens/s;
- peak RSS 2.128 GB.

This is a single-thread GitHub Actions CPU profile, not a benchmark of the user's machine. The full 2,048-token profile is being measured separately; do not extrapolate or publish an end-to-end training-time estimate until that result is available.

The 100M model's FP32 parameter, gradient, and AdamW-moment subtotal is 1,599,541,920 bytes (about 1.49 GiB), before activation/checkpoint storage, temporary buffers, framework overhead, and allocator fragmentation. The user's previously reported local machine has 3 CPU cores and about 5.8 GB RAM; full training throughput and peak memory must be checked against the actual selected training device before launching a multi-seed budget.

## 6. Current execution status

- 100M reference instantiated: yes, 99,971,370 parameters.
- CPU forward/backward at sequence 2: passed.
- AdamW one-step smoke: passed.
- Vectorized 64-token chunk profile: passed.
- Full sequence-2,048 profile: pending current CI.
- Approved 2B-byte corpus: not available; 0/14 source approvals.
- Formal 100M training runs: 0.
- Architecture promotion: not approved.
