# ANC grouped recurrent Newton forward throughput study v1

Date: 2026-12-20

## Research basis

ParaRNN (ICLR 2026) formulates a nonlinear recurrent sequence as a fixed-point system. Each Newton update becomes an affine recurrence, solved with an associative scan. The monoid composition is (J_r, r_r) ⊕ (J_l, r_l) = (J_r J_l, J_r r_l + r_r). The same algebra already appears in ANC's `_prefix` implementation. ParaRNN reports large speedups for its own cells and kernels; those results are not transferable to ANC without matched benchmarks.

Sources:
- ParaRNN ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/hash/57d8ebf4c2f050a6485f370d47656a9e-Abstract-Conference.html
- ParaRNN public implementation: https://github.com/bugkira/pararnn-torch
- Apple ML Research summary: https://machinelearning.apple.com/research/pararnn

## ANC-specific hypothesis

For each group, ANC's nonlinear recurrence is h_t = tanh(x_t + W h_{t-1}); the Newton Jacobian is J_t = diag(1 - f_t^2) W. ANC has 127 groups of width 16 in the canonical 99,807,776-parameter manifest. The Jacobian is dense within each 16-wide group but block diagonal across groups. This structure allows small dense 16x16 affine scan compositions in parallel over time.

## Experiment

The script benchmarks the existing production recurrence primitives directly: `grouped_tanh_scan` (exact serial reference) and `newton_states` (existing bounded Newton + recursive affine prefix scan). It uses the canonical group count/dimension, the same row-sum contraction bound and the same recurrent-weight initialization law as ANC-Omega. All four recurrent layer matrices are measured at sequence lengths 128, 512 and 2048, CPU single-thread by default. Reports include per-layer median latency, tokens/s, speedup, convergence acceptance, max state error, process peak RSS and CUDA peaks when run on CUDA.

This isolates one recurrent layer's forward solver. It excludes embeddings, projections, feed-forward layers, multi-timescale memory, backward, optimizer, activation checkpointing, DDP and full-model training. A faster isolated kernel does not imply faster end-to-end ANC training.

## Acceptance

- Every Newton run must be accepted without silent serial fallback.
- Newton output must match the exact serial state within `rtol=2e-5, atol=2e-5`.
- Performance is reported even when Newton is slower; no minimum speedup is assumed.
- Compare the median of three timed repeats after one warmup.
- The CPU workflow is a reproducible baseline; a CUDA benchmark on matched hardware is still required before changing the production backend.

## Reproduction

    python scripts/benchmark_anc_newton_forward.py --device cpu --threads 1 --seed 20261220 --sequence-lengths 128,512,2048 --warmup 1 --repeats 3 --newton-budget 5 --output reports/anc-newton-forward-throughput-v1.json

## Interpretation

The experiment is not a training run and does not claim model capability, convergence of language training, or speedup over Transformer/Mamba. It determines whether ANC's existing Newton/scan forward has a measurable sequence-length crossover on CPU, and records the evidence needed to decide whether to invest in fused GPU kernels.