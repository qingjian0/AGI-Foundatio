# AGI-10M 1000 Architecture Validation — refreshed mainline

**Branch:** `research/agi-10m-1000-architecture-v2`  
**Base:** current repository `main` at refresh time.  
**Status:** 1,000-candidate registry imported; two exact-10M reference prototypes added; all 1,000 variants still require candidate-specific compilation; training has not been run.

## 1. Mainline refresh

The earlier 1,000-candidate branch was 397 commits behind current `main`. This branch is based on current main, which contains the exact 129,600-parameter Foundation Candidate A/B implementations and the task-conditioned training/evaluation harness.

The earlier architecture-search implementation branch contains a separate 100-candidate compiler/module stack. It is not silently treated as the current mainline implementation.

## 2. Candidate registry

The imported registry contains 1,000 candidate specifications across 25 families:
- 600 established-architecture candidates;
- 200 theoretical architecture candidates;
- 200 original architecture hypotheses.

The registry is a research search space. A candidate ID or factor signature is not proof of a runnable neural architecture.

## 3. Exact 10M reference prototypes

Two exact-budget scale-ups are implemented in `src/agi_ai/scale10m.py`. These establish two 10M implementation baselines; they do not implement all 40 factor variants in their corresponding registry families.

### R10 — low-rank recurrent model

- Byte embedding/output table: 256 × 2,500 = 640,000
- Recurrent down projection: 1,872 × 2,500 = 4,680,000
- Recurrent up projection: 2,500 × 1,872 = 4,680,000
- **Total: exactly 10,000,000 trainable parameters**

### M10 — full-rank recurrent model with episodic state retrieval

- Byte embedding/output table: 256 × 2,500 = 640,000
- Full-rank recurrent transition: 2,500 × 2,500 = 6,250,000
- Query projection: 622 × 2,500 = 1,555,000
- Key projection: 622 × 2,500 = 1,555,000
- **Total: exactly 10,000,000 trainable parameters**

The episodic memory buffer is runtime state and is not included in trainable parameter count. Both models tie the input embedding and output projection through the same parameter storage.

## 4. Coverage truth table

- Exact-10M reference prototypes: 2.
- Candidate families with a reference prototype: recurrent and memory-augmented.
- Candidate variants individually implemented: **0 of 1,000**.
- Candidate variants still requiring compilation and runtime-factor validation: **1,000**.
- The other 23 families do not yet have a corresponding 10M reference prototype.

The coverage report distinguishes reference-family coverage from candidate-level implementation. This prevents the 40 recurrent or memory-memory candidate specifications from being misreported as 40 implemented variants.

Run:
```bash
python scripts/audit_agi_10m_registry.py
pytest -q tests/test_scale10m.py tests/test_agi_10m_registry.py
```

## 5. Validation gates

1. Registry integrity: 1,000 unique IDs and runtime signatures, 25 families, correct provenance allocation.
2. Exact parameter audit: both R10 and M10 equal 10,000,000 trainable scalars.
3. Runtime audit: forward shapes, finite outputs, gradients for every trainable tensor, and streaming-state equivalence.
4. Training pilot: one optimizer update, then matched short training for R10/M10 using the same data, seeds, optimizer, and token budget.
5. Candidate compilation: instantiate each of the 1,000 factor configurations; report exact parameter count, active parameters, runtime memory, and unsupported mechanisms.
6. Capability evaluation: language modeling, delayed recall, causal intervention, compositional generalization, planning, error correction, and cross-task transfer.
7. Family expansion: implement remaining established families before claiming broad coverage of the portfolio.

## 6. Promotion rule

No architecture is ranked as a winner until it is implemented, parameter-audited, trained, and evaluated under matched conditions. Synthetic benchmark results are retained per task and do not alone establish general intelligence.

## 7. Immediate next milestone

Run clean-checkout CI for the two exact-10M reference prototypes, then run a matched R10-versus-M10 training pilot. In parallel, port and adapt the architecture compiler as a separately versioned implementation layer, preserving the current Foundation mainline and its exact 129,600-parameter baseline.
