# ANC-100M long-sequence gradient parity study

Date: 2026-12-20  
Base: `main` at `185722a591be1af688082fde54202b785af07498`  
Baseline evidence: [full-size 8-token parity run 50619723742](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50619723742)

## Objective

Extend the full 99,807,776-parameter ANC serial/tree/Newton gradient-parity test beyond the existing 8-token probe. The test keeps the exact serial PyTorch recurrence as the reference and checks the full parameter-gradient vector under a token-varying cross-entropy objective plus recurrent, fast-memory and slow-memory state losses.

## Matrix

- Sequence lengths: 16, 32, 64, 128.
- Batch size: 1.
- Seed: 20261220; same initialization/data seed at every sequence length.
- Device: CPU, one OpenMP/MKL thread.
- Backends: serial forward + tree VJP; Newton forward + tree VJP.
- Compared outputs: logits, recurrent/fast/slow final states, scalar loss, every trainable tensor gradient, global gradient relative L2 error, and Newton convergence in every layer.
- Process measurements: wall time and peak RSS per sequence length.

## Acceptance rules

- Every parameter gradient must exist and be finite.
- Per-tensor gradients must satisfy `rtol=2e-3, atol=2e-5`.
- Global gradient relative L2 error must be at most `2e-4`.
- Logit tolerance: `rtol=5e-5, atol=2e-6`.
- Final-state maximum absolute error must be at most `2e-6`.
- Newton must converge in all recurrent blocks; silent serial fallback fails the cell.

## Interpretation boundary

This is a random-initialization full-parameter numerical correctness study. It does not measure pretraining, language quality, long-context retrieval, AGI capability, or speedup versus the serial production reference. A passing 128-token cell does not establish 2K/8K/long-context training parity.

Per-length JSON artifacts are uploaded by the workflow. Results are appended after the matrix finishes; failed lengths remain explicit failures and are not averaged away.
