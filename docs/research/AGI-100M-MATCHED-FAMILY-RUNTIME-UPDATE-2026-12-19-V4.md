# AGI-100M matched-family runtime update — 2026-12-19 (v4)

## Evidence identity

- PR #47 branch: `research/agi-10m-1000-architecture-v2`
- Verified base HEAD: `598fd8f58a20c661bd585f105ea3d2316f04ff73`
- Foundation validation: [run 50455246614](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455246614) — success.
- Architecture prototype validation: [run 50455246588](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455246588) — success.
- Four-family CPU profiles: [run 50455246612](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455246612) — Transformer, SSM, RWKV successful; Linear Attention still running when recorded.
- Four-family AdamW steps: [run 50455246617](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455246617) — Transformer, SSM, RWKV successful; Linear Attention still running when recorded.

Conditions for completed family profiles: CPU, PyTorch 2.16.0+cpu, one thread, batch size 1, FP32, sequence length 2,048. The Transformer result is the 2,048 rung of a four-rung isolated memory ladder.

## Latest 2,048-token CPU profiles

| Family | Parameters | Forward (s) | Backward (s) | Forward tok/s | Backward tok/s | Peak RSS after backward |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 100,024,704 | 9.559 | 14.357 | 214.24 | 142.64 | 5.863 GB |
| Diagonal SSM | 99,999,240 | 15.463 | 29.653 | 132.45 | 69.07 | 3.846 GB |
| RWKV-inspired | 99,999,672 | 9.972 | 19.295 | 205.38 | 106.14 | 4.358 GB |
| Linear Attention | — | pending | pending | pending | pending | pending |

All three completed profile artifacts report finite gradients. In this rerun, Transformer has the lowest measured forward and backward time among the three completed families; RWKV is close in forward speed and uses less memory; SSM uses less memory but is slower. The Linear Attention job is still running, so no four-family ranking is complete. Hosted CPU timings are not model-quality results and should not be generalized to accelerator training.

## Latest full-context AdamW single-step profiles

Optimizer: AdamW, learning rate 0.0003, betas (0.9, 0.95), weight decay 0.1, foreach disabled, one synthetic step, batch size 1, sequence length 2,048.

| Family | Forward (s) | Backward (s) | AdamW step (s) | Peak RSS before/after step |
|---|---:|---:|---:|---:|
| Transformer | 11.711 | 18.203 | 0.290 | 5.919 GB |
| Diagonal SSM | 17.944 | 47.808 | 0.452 | 4.098 GB |
| RWKV-inspired | 8.670 | 19.108 | 0.159 | 4.369 GB |
| Linear Attention | pending | pending | pending | pending |

For each completed family, the artifact verifies finite gradients, finite optimizer state, and a changed parameter probe. The three completed jobs use the same optimizer hyperparameters but timings remain one-step engineering measurements, not matched-budget learning curves.

## Interpretation

1. Keep Transformer and RWKV as the current runtime-speed leaders to compare in a controlled learning experiment; this rerun slightly favors Transformer on the measured 2,048-token forward/backward profile.
2. Keep diagonal SSM as a lower-memory candidate; its current CPU backward and optimizer-step times are materially slower.
3. Do not eliminate Linear Attention until its current profile and optimizer jobs finish.
4. Do not declare a family winner from synthetic random-token losses or single-step timings.

## Validation and training boundary

- Foundation validation and the architecture prototype workflow passed on this HEAD.
- The 100M full-context profile and AdamW workflows are still in progress because the Linear Attention jobs are unfinished.
- All completed AdamW artifacts are one synthetic update. They do not establish learning, generalization, convergence, or a stable training throughput.
- Formal 100M pretraining runs remain 0.

Promotion still requires all four family jobs complete on the same protocol, frozen tokenizer and approved corpus, equal token budgets, at least three seeds, held-out capability evaluation, checkpoint recovery, and comparable accelerator measurements.
