# ANC-100M long-sequence gradient parity study

Date: 2026-12-20  
Base: `main` at `185722a591be1af688082fde54202b785af07498`  
Implementation commit: `c3d7dc59d2c1ff585df15032de7369380581b5e8`  
CI: [run 50620406531](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50620406531)  
Baseline: [full-size 8-token parity run 50619723742](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50619723742)

## Objective

Extend the full 99,807,776-parameter ANC serial/tree/Newton gradient-parity test beyond the existing 8-token probe. The test keeps the exact serial PyTorch recurrence as the reference and checks the full parameter-gradient vector under a token-varying cross-entropy objective plus recurrent, fast-memory and slow-memory state losses.

## Matrix and measured results

- Batch size 1; fixed seed 20261220; CPU, one OpenMP/MKL thread; PyTorch 2.7.1.
- Every cell compares serial-forward Tree VJP and Newton-forward Tree VJP against exact serial PyTorch autograd.
- All four matrix cells passed, including Ruff, numerical assertions and per-cell artifact upload.

| Sequence | Serial/tree global grad relative L2 | Newton/tree global grad relative L2 | Newton layers converged | Newton max state abs error | Newton max grad abs error | Wall time | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4.1531e-7 | 6.6182e-7 | 4/4 | 1.0524e-6 | 2.7195e-7 | 5.69 s | 1,657 MiB |
| 32 | 4.1913e-7 | 6.5705e-7 | 4/4 | 1.2368e-6 | 1.3947e-7 | 5.86 s | 1,653 MiB |
| 64 | 5.3053e-7 | 8.3409e-7 | 4/4 | 1.2442e-6 | 1.0990e-7 | 7.53 s | 1,679 MiB |
| 128 | 4.4404e-7 | 6.7743e-7 | 4/4 | 1.3113e-6 | 5.2154e-8 | 7.74 s | 1,741 MiB |

All 4/4 cells completed successfully. Every parameter gradient was present and finite; per-tensor gradient tolerances passed; logits, loss and recurrent/fast/slow state tolerances passed; Newton converged in all four recurrent blocks. The maximum observed Newton global gradient relative L2 error was 8.3409e-7 at 64 tokens, far below the 2e-4 gate.

## Per-length artifacts

- [16 tokens — artifact 17362904377](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50620406531/artifacts/17362904377)
- [32 tokens — artifact 17363817239](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50620406531/artifacts/17363817239)
- [64 tokens — artifact 17362789703](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50620406531/artifacts/17362789703)
- [128 tokens — artifact 17363233500](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50620406531/artifacts/17363233500)

## Acceptance rules

- Every parameter gradient exists and is finite.
- Per-tensor gradients: `rtol=2e-3, atol=2e-5`.
- Global gradient relative L2: at most `2e-4`.
- Logit tolerance: `rtol=5e-5, atol=2e-6`.
- Final-state maximum absolute error: at most `2e-6`.
- Newton converges in every recurrent block; silent serial fallback fails the cell.

## Interpretation boundary

This is a single-seed random-initialization full-parameter numerical correctness study. It does not measure pretraining, language quality, long-context retrieval, AGI capability, or speedup versus the serial production reference. Passing 128 tokens does not establish 2K/8K or longer-context training parity. The exact serial PyTorch implementation remains the production reference pending longer-sequence and real-hardware performance evidence.
