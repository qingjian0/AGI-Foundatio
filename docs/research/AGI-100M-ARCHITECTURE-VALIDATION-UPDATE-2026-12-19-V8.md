# AGI-100M architecture validation update V8 — 2026-12-19

## Scope and provenance

This report records a new, independent CI measurement round. Do not average it with V7 or older rounds.

- Repository: `qingjian0/AGI-Foundatio`
- PR: #47
- Evidence branch HEAD before this report: `19f15f9a9e700ca1088851f44f9980a4dbb3cb8a`
- 10M architecture prototype validation: [run 50472754284](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50472754284), success.
- Foundation validation: [run 50472754288](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50472754288), success.
- 100M full-context profile: [run 50472691738](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50472691738), all four jobs successful.
- 100M AdamW full-context step: [run 50472691757](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50472691757), all four jobs successful.
- The later rerun on HEAD `19f15f9` has another profile run [50472754264](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50472754264) and AdamW run [50472754273](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50472754273); both were queued when this report was prepared. V8 uses only completed run artifacts above.

## Measurement conditions

CPU, PyTorch 2.16.0+cpu, one thread, batch size 1, FP32, sequence length 2,048. Each architecture runs in an isolated GitHub Actions job. AdamW uses learning rate 0.0003, betas (0.9, 0.95), weight decay 0.1, foreach=false, and one optimizer step.

## 100M full-context forward/backward profiles

| Family | Trainable parameters | Forward (s) | Backward (s) | Peak RSS after backward |
|---|---:|---:|---:|---:|
| Transformer | 100,024,704 | Not timed in this memory-ladder job | Not timed in this memory-ladder job | 5.853 GB at 2,048 tokens |
| Diagonal SSM | 99,999,240 | 16.485 | 42.334 | 3.732 GB |
| RWKV-inspired | 99,999,672 | 11.288 | 23.270 | 4.543 GB |
| Linear Attention | 99,971,370 | 57.083 | 155.319 | 3.039 GB |

All four jobs passed. The Transformer memory ladder passed all four context rungs (256, 512, 1,024, 2,048); its 2,048-token peak RSS was 5,853,102,080 bytes. The Transformer memory-ladder script records memory and rung completion but does not emit comparable forward/backward timings, so V7 Transformer timings are deliberately not copied into this V8 timing table.

## 100M full-context AdamW single-step profiles

| Family | Forward (s) | Backward (s) | AdamW update (s) | Optimizer state (bytes) | Peak RSS after update |
|---|---:|---:|---:|---:|---:|
| Transformer | 13.646 | 20.404 | 0.391 | 800,198,220 | 5.919 GB |
| Diagonal SSM | 19.051 | 54.031 | 0.505 | 799,994,508 | 3.931 GB |
| RWKV-inspired | 7.143 | 22.323 | 0.339 | 799,998,828 | 4.394 GB |
| Linear Attention | 66.830 | 192.358 | 0.930 | 799,771,140 | 3.020 GB |

All four AdamW jobs passed. Each verifies finite gradients, finite optimizer state, and a changed parameter probe after the update. These are single-step execution measurements, not convergence or learning-quality results.

## Interpretation

- The four architecture families now all pass the same 2,048-token CPU full-context forward/backward or memory-ladder job, and all four pass one full-context AdamW update.
- In this AdamW round, RWKV has the shortest measured forward, backward, and optimizer-update times. Transformer has the highest measured peak RSS. Linear Attention has the lowest measured peak RSS but the longest compute time.
- The SSM/RWKV/Linear full-context timings are from separate CI jobs; CPU runner variance and implementation differences remain. Treat these as engineering observations, not a robust architecture ranking.
- The Transformer forward/backward timing is intentionally left blank for this round because its memory-ladder artifact does not report those timings.
- Keep Transformer, SSM, and RWKV in the primary matched-training set; retain Linear Attention as a lower-memory optimization track. This is a research shortlist, not a model-quality winner.

## 10M implementation coverage

The 10M validation workflow passed on the current PR head. It validates the registry, family contracts, factor applicability, and four family-native reference compilers (Transformer, diagonal SSM, RWKV-inspired, Linear Attention). It does not instantiate or train all 1,000 candidate variants.

Current coverage boundary:
- Candidate registry: 1,000 specifications across 25 families.
- Family-native reference compilers/runtime smoke: 4.
- Individually implemented and runtime-validated candidate variants: 4 reference candidates, not 1,000.
- Matched candidate-specific training runs: 0.

## Training-data and pretraining boundary

The 2B-unit corpus plan is structurally valid, with 14 used source IDs and 0 approved sources in the last verified audit. Its status remains `valid_plan_pending_human_approvals`. The current plan's units are UTF-8 byte tokens under the identity byte-tokenizer contract; historical SentencePiece token counts must not be compared as if they were byte-token counts.

Formal 100M pretraining runs remain 0. The current results validate architecture instantiation, CPU runtime, and one synthetic AdamW update only. They do not establish learning curves, held-out capability, sample efficiency, generalization, or AGI.

## Next evidence gates

1. Complete the new-head profile and AdamW reruns (runs 50472754264 and 50472754273).
2. Run repeated matched-token-budget training with a frozen approved corpus, tokenizer, optimizer, evaluation suite, and at least three seeds.
3. Record end-to-end optimizer-step-inclusive tokens/s, peak memory, checkpoint recovery, validation loss, and held-out task metrics.
4. Preserve per-seed distributions and frozen promotion thresholds; do not promote an architecture based on single-run CPU throughput.
