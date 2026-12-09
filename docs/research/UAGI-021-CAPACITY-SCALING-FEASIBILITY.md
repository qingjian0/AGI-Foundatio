# UAGI-021 — Capacity scaling feasibility and architecture gate

**Status:** architecture research memo; no scalable model implementation or training run has been completed.
**Parent:** UAGI-020 objective/benchmark redesign.
**Required parameter tiers:** 129,600; 1,296,000; 129,600,000; 1,296,000,000 trainable parameters.

## 1. Executive decision

Do not implement the 1.296亿 or 12.96亿 tier by simply increasing the current hidden width, and do not create thousands of sequential recurrent layers merely to hit a parameter target.

The existing FoundationModel has byte vocabulary 256, hidden state 360, low-rank recurrent rank 52, tied input/output embedding 256 × 360, and recurrent factors 52 × 360 and 360 × 52. Its exact trainable parameter count is 129,600.

Its parameter equation is:

```text
P(H,R)=256H+2HR=H(256+2R)
```

The current point is P(360,52)=129,600. Extrapolating this formula to very large R while keeping H=360 creates an overcomplete factorization: the effective recurrent map cannot have rank greater than 360. This may add redundant parameterization without adding comparable state capacity.

## 2. What naive scaling implies

For a tied byte embedding and one full-rank recurrent matrix, a simple dense reference has:

```text
P(H)=256H+H²
```

Approximate hidden widths needed to approach each target are:

| Target | Approx. hidden width | Approx. parameters at that width |
|---:|---:|---:|
| 129,600 | 254 | 129,540 |
| 1,296,000 | 1,017 | 1,294,641 |
| 129,600,000 | 11,256 | 129,579,072 |
| 1,296,000,000 | 35,872 | 1,295,983,616 |

These are mathematical scale estimates, not exact target configurations. A production implementation must solve the exact integer parameter budget and instantiate/count every trainable tensor. Width-only scaling becomes expensive because recurrent compute per token grows approximately quadratically with width.

A depth-only alternative at fixed width 360 would require roughly 10, 1,000, and 10,000 additional 360×360 matrices to add the 10×, 1,000×, and 10,000× capacity increments. If applied sequentially, this is not a practical inference architecture.

## 3. First-order memory floor

Approximate memory per parameter, before activations and runtime overhead:
- FP32 weights only: 4 bytes/parameter.
- Typical Adam training state with FP32 weights, gradients, and two FP32 moments: about 16 bytes/parameter.

| Tier | FP32 weights only | Approx. Adam training state |
|---:|---:|---:|
| 129,600 | 0.52 MB | 2.1 MB |
| 1,296,000 | 5.18 MB | 20.7 MB |
| 129,600,000 | 518.4 MB | 2.07 GB |
| 1,296,000,000 | 5.18 GB | 20.74 GB |

These are lower-bound planning estimates in decimal units. They exclude activations, temporary workspaces, allocator fragmentation, dataloaders, checkpoint duplication, communication buffers, and possible master-weight copies. Actual peak memory must be measured. XL is not a sensible CPU-CI training target.

## 4. Architecture candidates to test

### A. Dense width scaling

Keep the same tokenization and recurrent model class, increase hidden width, and adjust factorization to hit exact counts.

Advantages: simplest parameter-scale interpretation; all parameters can be active on every token. Risks: quadratic recurrent compute; major change in state dimension; optimizer and memory costs; scale becomes confounded with changed inductive bias.

Use this as a dense reference at S and M initially. Do not assume L or XL is feasible without measured FLOPs/token and memory.

### B. Deep recurrent stack

Keep a moderate state width and add recurrent transformation blocks.

Advantages: preserves per-layer state width; can increase compositional depth. Risks: sequential latency and optimization difficulty; thousands of layers at L/XL are not credible. A depth design must use a modest, explicitly bounded number of layers.

### C. Sparse routed expert capacity

Keep a shared recurrent core and add a bank of expert transformations. A router activates only a small top-k subset per token.

Advantages: total stored parameter capacity can grow much faster than active parameters and per-token compute; offers a plausible research path for L/XL. Risks: router collapse, expert under-utilization, routing instability, load imbalance, expert interference, communication/offload overhead, and mismatch between nominal and active capacity.

Required reporting:
- total trainable parameters;
- active parameters per token and per example;
- expert selection frequency and entropy;
- fraction of dead/underused experts;
- routing/load-balance loss;
- measured FLOPs/token, latency, throughput, and peak memory;
- performance on in-distribution and structural/model-class OOD.

Do not count inactive experts as active compute. Do count all trainable experts in total parameter count.

### D. Hybrid width + sparse experts

A modestly wider shared core plus a controlled expert bank is the leading hypothesis for L/XL, but it is not selected or validated. Compare it against dense M and a small expert prototype before committing to the large tiers.

## 5. Recommended staged architecture gate

1. S reference: preserve the existing 129,600 model unchanged.
2. M dense prototype: create an exact 1,296,000-parameter variant; test initialization, forward/backward, gradient flow, deterministic count, and benchmark compatibility.
3. M expert prototype: build a small sparse expert variant and compare total-vs-active compute with dense M.
4. L feasibility gate: proceed only after measured M scaling behavior, memory, and throughput support a credible extrapolation. Require a hardware/compute estimate before allocating 129.6m parameters.
5. XL feasibility gate: require sharding/offload or suitable accelerator resources, a verified checkpoint strategy, and measured expert routing. Do not make XL a mandatory CI job.
6. At each gate, stop if larger models increase cost without improving structural OOD, model-class OOD, selective reliability, or free generation.

## 6. Exact parameter accounting rules

- Count every requires_grad=True parameter from the instantiated module.
- Include embeddings, recurrent transformations, routers, experts, normalization parameters, output heads, and auxiliary trainable modules.
- Exclude fixed runtime state, caches, non-parametric episodic memory, and optimizer state from model parameter count; report them separately.
- Verify tied/shared tensors are counted once by unique parameter identity.
- Report total parameters and active parameters separately for routed models.
- Add exact-count tests for all four targets; no nominal config value may substitute for the instantiated count.
- Record architecture manifest, tensor shapes, dtype, initialization method, seed, and model source commit for each experiment.

## 7. Fair-comparison protocol

Parameter count is only one axis. For each comparison, report parameter-matched results, update-matched results, compute-matched results where feasible, tokens/bytes processed, active and total parameters, FLOPs or documented proxy, wall-clock time, throughput, and peak accelerator/host memory.

If batch size, sequence length, optimizer, schedule, or precision changes between scales, mark the comparison as confounded and run a controlled sensitivity test. Do not claim a pure parameter-scaling effect from unmatched compute.

## 8. Go/no-go criteria

A scale is eligible for confirmatory training only after exact parameter count is unit-tested; forward and backward passes complete without NaN/Inf; gradient norms are finite and monitored; output shape and decoding contracts match the baseline; checkpoint save/load round-trip succeeds; deterministic seed behavior is tested; memory and throughput are measured on the intended runner; and UAGI-020 benchmark splits and leakage checks pass.

A larger model is not promoted on lower training loss alone. It must improve predeclared held-out capability metrics, especially structural/model-class OOD and calibrated selective decisions, without unacceptable false attribution.

## 9. Current limitations and next implementation slice

No S/M/L/XL scalable architecture has yet been implemented in this memo. No large model has been instantiated, trained, or benchmarked here.

The next safe coding slice is an isolated model-scaling module and tests for parameter-count formula and exact target solver; instantiated parameter manifests; tied-weight uniqueness; forward/backward smoke tests for S and M; and a small top-k expert routing prototype with expert-load metrics.

Only after that slice passes should L/XL architecture and compute planning proceed.
