# ANC-100M external learning-rate pilot — 16-step matched CPU study

Date: 2026-12-20
CI run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50619441387
Branch head: `9b6982b531e60ab30f39faba42dabe89f6539c38`

## Protocol

- Model: exact ANC-Omega, 99,807,776 trainable parameters.
- Three seeds: 211, 307, 401.
- Two matched AdamW learning rates: 3e-4 and 3e-5.
- 16 optimizer steps per arm; sequence length 32; batch size 1; 512 processed byte tokens per arm.
- Same seed-specific initialization, train windows, and evaluation panels across both rates.
- Train source: CPython `60403a5409ff2c3f3b07dd2ca91a7a3e096839c7`, `Doc/tutorial/introduction.rst`.
- Development panel: same pinned CPython revision, `Doc/tutorial/controlflow.rst`.
- Independent holdout panel: Julia `c769e659c441ccb3f26352557cf13cfb81409b5e`, `doc/src/manual/variables.md`.
- 256 scored bytes per panel after the frozen 512:769 span selection.
- CI matrix completed successfully for all three seeds.

## Aggregate bits-per-byte

Lower is better.

| Metric | Initial | LR 3e-4 after 16 steps | LR 3e-5 after 16 steps |
|---|---:|---:|---:|
| Development BPB | 8.4755 | 5.8511 | 5.7589 |
| Independent holdout BPB | 8.4432 | 6.0044 | 5.4310 |

The lower rate improved mean held-out BPB by 0.5735 relative to 3e-4. It also slightly improved mean development BPB by 0.0922.

## Per-seed final BPB

| Seed | LR 3e-4 dev | LR 3e-4 holdout | LR 3e-5 dev | LR 3e-5 holdout |
|---:|---:|---:|---:|---:|
| 211 | 6.0853 | 6.0512 | 5.7777 | 5.3910 |
| 307 | 5.4865 | 5.7922 | 5.5814 | 5.3362 |
| 401 | 5.9814 | 6.1699 | 5.9176 | 5.5657 |

The 3e-5 arm improves holdout on all three seeds. Development results are mixed at the individual-seed level, although the aggregate mean is lower.

## Interpretation

This is useful early optimization evidence: 3e-4 causes a large first-step BPB spike on both panels, while 3e-5 starts with a much smaller transient and finishes with lower holdout BPB. It supports testing a smaller initial learning rate for ANC rather than assuming the baseline rate transfers unchanged.

It is not a production learning-rate decision. Each arm sees only 512 byte tokens and 16 optimizer updates, with small document panels. This is far below the 2B-byte-token training plan and cannot estimate convergence, generalization across domains, or a stable scaling law. Do not replace the formal schedule on this result alone.

## Next experiment

Run a wider matched sweep at 1e-5, 3e-5, 1e-4 and 3e-4 with warmup/cosine variants, at least 3 seeds, 16K/256K/2M processed-token budgets, multiple independent documents per category, and fixed validation/holdout hashes. Report training and held-out BPB, gradient norms, update-to-weight ratio, throughput, peak memory, and checkpoint recovery. Keep the formal corpus approval gate separate from this small public-document engineering probe.
