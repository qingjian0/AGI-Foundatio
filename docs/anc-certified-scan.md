# ANC grouped nonlinear scan: reference experiment (2026-12-20)

This is an experimental NumPy float64 reference, not a trained model or GPU
kernel. It is motivated by DEER and quasi-DEER/ELK (arXiv:2309.12252,
arXiv:2407.19115); Newton parallelization itself is prior art.

## Method

For h[t] = tanh(W[t] h[t-1] + x[t]), block-diagonal state groups let us
compute Newton corrections by affine prefix scans. The candidate is clipped
to [-1,1]. A real-arithmetic state error bound propagates the absolute
nonlinear residual through |W|. A second, locally invariant box certificate
uses a tanh derivative bound on each candidate preactivation interval,
allowing saturated recurrences to pass even when global contraction fails.
The minimum of valid bounds remains valid.

For fixed upstream g, reverse prefix scans compute the recurrence VJP.
A second reverse scan propagates actual adjoint residuals and derivative
uncertainty to bound errors in x, W and h0 gradients. If the forward or
gradient bound fails, the reference serial recurrence is replayed.
The VJP approximates the mathematical recurrence, not the executed Newton
iteration program; variable upstream gradients require an additional bound.
Floating point bounds are not outward-rounded formal interval certificates.
The reference now uses a work-efficient, chronological pair-reduction tree.
It has O(log T) levels and O(T) affine compositions, with O(T) additional
matrix/vector storage; dense group composition still costs cubic arithmetic.
Floating point regrouping can change overflow and roundoff, so certificates
retain exact serial fallback.

## Reproduction

    OPENBLAS_NUM_THREADS=1 python scripts/test_anc_certified_scan.py

9 unittest cases include 60 configurations (T=1,17,128,512,4096;
four row-norm caps, three seeds), finite differences for all three gradient
types, nonzero initial states, chunked forward, forced fallback, invalid
inputs, empty/ragged noncommuting scan lengths, input immutability, and a saturated 2048-step noncontracting regression.

Local NumPy 2.3.5, CPU, Python 3.12.16:
- 60/60 configurations satisfied numerical comparisons against serial.
- 57/60 accepted both estimates; 3/60 fell back.
- Maximum state difference 8.110578875175634e-11.
- Maximum of x/W/h0 gradient differences 1.1777301356374892e-10.
- The 2048-step saturated regression passed with a row norm of 2.
- No GPU throughput, training loss, or memory advantage was measured.
- Local paired microbenchmark (seed 7, B=2, G=3, D=4, nine alternating
  repetitions, median, OPENBLAS_NUM_THREADS=1): at T=4096, old doubling
  scan 28.020 ms versus tree 5.871 ms; T=16384, 117.497 versus 23.051 ms.
  All four measured lengths agreed within 8.89e-16. This is CPU operator
  timing, not an end-to-end model throughput measurement.
- The stored JSON contains individual sweep rows; timing is diagnostic only,
  not a matched performance benchmark.

Next experiment: port to PyTorch, validate custom backward against autograd,
then compare matched training with Gated DeltaNet, Kimi Delta Attention and
Mamba-3. Use bounded chunking and groupwise fallback before GPU optimization.
