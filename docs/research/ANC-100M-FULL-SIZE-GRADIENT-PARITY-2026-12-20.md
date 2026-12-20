# ANC-100M full-size tree/Newton gradient parity — 2026-12-20

Date: 2026-12-20
PR: #70
CI run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50619723742
Artifact: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50619723742/artifacts/17362958255
Merged commit: `a4487844daaf12cd7b9659dc09ab94d720c39f34`

## Protocol

- Exact production manifest: 99,807,776 trainable parameters.
- PyTorch 2.7.1+cpu, Python 3.12.16, CPU, one thread.
- Random initialization seed 20261220.
- Batch size 1, sequence length 8.
- Reference: ordinary serial PyTorch recurrence and autograd.
- Candidates: serial forward with tree VJP; Newton forward with tree VJP.
- Loss: token-varying cross-entropy weights plus recurrent-state, fast-memory-state, and slow-memory-state terminal losses.
- Compared logits, all final recurrent/memory states, scalar loss, and gradients for every trainable parameter.
- Serial reference gradients are copied to CPU and the serial model is released before constructing the candidate model, keeping peak resident model count at one.

## Results

| Backend | Newton layers accepted | Max state absolute error | Max gradient absolute error | Global gradient relative L2 | Loss absolute error |
|---|---:|---:|---:|---:|---:|
| Serial forward + tree VJP | — | 0 | 4.1723e-7 | 4.1746e-7 | 0 |
| Newton forward + tree VJP | 4/4 | 1.1176e-6 | 6.7055e-7 | 6.6265e-7 | 4.7684e-7 |

The workflow also ran Ruff on the new script and uploaded a machine-readable JSON artifact. All assertions passed.

## What this establishes

- The tree VJP matches the ordinary serial-autograd gradient across the full 99.8M parameter set for this short random-initialization case.
- The Newton forward solver converged in all four ANC layers without silently falling back to the serial forward.
- Token-varying output gradients and final losses on all three recurrent/memory state streams were included.

## What it does not establish

- No language-model pretraining or learning-curve evidence.
- No long-sequence or long-context parity beyond 8 tokens.
- No CUDA/Triton kernel, GPU speedup, or memory-throughput improvement.
- No directed-rounding or end-to-end floating-point certificate.
- No model-quality improvement or AGI capability.

The production training default remains the exact serial reference until longer-sequence parity and real-hardware throughput/memory measurements demonstrate a net improvement.
