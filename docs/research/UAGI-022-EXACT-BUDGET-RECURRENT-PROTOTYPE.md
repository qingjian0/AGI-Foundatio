# UAGI-022 — Exact-budget 1.296M recurrent prototype

> 来自 [PR #11](https://github.com/qingjian0/AGI-Foundatio/pull/11) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

**Status:** implementation committed; runtime validation pending CI.  
**Branch:** research/uagi-022-scaled-recurrent-prototype  
**Purpose:** establish the first 10× dense capacity point without changing the existing 129,600-parameter baseline.

## 1. Model configuration

The new isolated module is `src/agi_ai/scaled_foundation.py`. It does not modify Candidate A or Candidate B.

The model keeps:
- byte vocabulary of 256;
- one tied input/output embedding table;
- explicit recurrent low-rank factors;
- recurrent hidden state carried between chunks;
- no external pretrained components.

The M-tier configuration is:
- hidden size H = 720;
- recurrent rank R = 193;
- recurrent residual blocks L = 4.

Exact trainable parameter equation:

```text
P = 256H + 2LHR
  = 256×720 + 2×4×720×193
  = 184,320 + 1,111,680
  = 1,296,000
```

The instantiated model checks the expected count during construction and fails closed on mismatch.

## 2. Why this is a controlled first step

The 10× tier is large enough to exercise nontrivial width/depth scaling but still small enough for CPU forward/backward smoke tests. It is not a claim that the model has ten times the reasoning ability.

The architecture differs from the S-tier in width, rank, and number of recurrent transformations. Consequently, results must be described as a capacity-scaled architecture comparison, not a pure parameter-count causal effect. UAGI-020 still requires compute, token exposure, optimizer updates, and OOD performance to be reported.

## 3. Tests added

`tests/test_scaled_foundation.py` covers:
1. exact instantiated parameter count;
2. agreement between the parameter formula and the actual manifest;
3. forward output/state shapes and finite values;
4. finite gradients reaching every trainable tensor;
5. chunked execution matching full-sequence execution;
6. rejection of a configuration that misses the requested exact budget;
7. a small unbudgeted configuration for formula auditing.

## 4. Explicit non-claims

This slice does not implement:
- 129,600,000-parameter or 1,296,000,000-parameter models;
- sparse experts or routing;
- the B0–B4 UAGI-020 objectives;
- the redesigned causal benchmark;
- any confirmatory training or capability evaluation.

The existing S-tier model remains untouched. L/XL design is gated on measured M-tier runtime, gradient behavior, and resource use.

## 5. Validation status

The source and tests are committed. The current execution environment could not clone GitHub because DNS/network access to github.com was unavailable. Therefore no local pytest result is claimed. CI must be run through the pull request before this prototype is treated as validated.
