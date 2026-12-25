# ANC Newton iteration-budget sweep v1

Date: 2026-12-20

## Motivation

The CPU baseline shows that the existing five-update Newton plus recursive affine-prefix scan is numerically accepted but 13.97x–25.94x slower than the exact serial forward. This experiment tests whether the full five-update budget is unnecessarily expensive or whether low budgets fall back to the serial reference.

## Method

The benchmark uses the production `newton_states` function unchanged. During each sequential benchmark call, a temporary wrapper counts top-level `_prefix` invocations, excluding recursive subcalls. For budgets 1, 2 and 3 it records all timed-run acceptance flags, prefix updates, latency and state error only when Newton was accepted. When Newton is not accepted, the implementation's serial fallback is explicitly marked and is not scored as a successful Newton result. The full budget-5 run remains the control.

All measurements keep the canonical ANC grouped recurrence, 127 groups x 16 dimensions, same seed/weights/inputs, CPU single-thread, 128/512/2048 sequence lengths, four layers, one warmup and three timed repeats.

## Reproduction

    python scripts/benchmark_anc_newton_forward.py --device cpu --threads 1 --seed 20261220 --sequence-lengths 128,512,2048 --warmup 1 --repeats 3 --newton-budget 5 --newton-budgets 1,2,3 --output reports/anc-newton-budget-sweep-v1.json

## Interpretation

This is an iteration-cost diagnostic, not a training result. The output distinguishes accepted Newton solutions from serial fallback; a fast fallback must not be described as a fast parallel solver. A lower accepted budget is only a candidate optimization and still needs gradient parity and end-to-end throughput measurements.