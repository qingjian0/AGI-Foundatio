# AGI-Foundatio

Research program for a native, general-purpose intelligence architecture, built through falsifiable hypotheses and reproducible experiments.

## Objective

Build toward a system that can learn from experience, form and revise internal representations, reason causally and logically, plan, use language, transfer knowledge across domains, maintain memory, and improve through controlled self-experimentation. The target is local-first execution. No architecture, parameter count, fluent output, unit test, or narrow benchmark is treated as evidence of AGI by itself.

## Core-and-expansion model strategy

The user's intended architecture is a **core-preserving growth strategy**, not a replacement of the original small model by an unrelated 0.1B model:

| Tier | Exact target | Relationship | Status |
|---|---:|---|---|
| **A Core** | **129,600** | Original core parameterization and recurrent mechanism | Executable prototype; not yet capability-validated |
| **A-Expanded** | **129,600,000 (1.296 亿 = 0.1296B)** | A-derived expansion, exactly 1,000× the A Core total budget | Research target; expansion architecture not yet implemented |
| **Large-scale successor** | **1,000,000,000 (1B)** | Further scale-up derived from validated A-Expanded bottlenecks | Optional later target; not a substitute for the A lineage |

The expansion budget arithmetic is explicit:
- A Core: 129,600 trainable scalars.
- Additional expansion capacity: 129,470,400 trainable scalars.
- A-Expanded total: 129,600 + 129,470,400 = 129,600,000 trainable scalars.

**Important:** 1.296 亿 is 129.6 million, or 0.1296B; it is not 0.1B exactly. Do not round the exact target to 100 million. The 1B successor is a distinct later tier, not the user's 1.296 亿 expansion target.

The key architectural hypothesis is that the original A mechanism remains an identifiable, testable computational core while added trainable capacity grows around it. Whether A must remain byte-for-byte unchanged, remain trainable, or be copied into specialized modules is an open design decision requiring controlled experiments. See [A core and expansion research policy](docs/model-scale-policy.md).

## A Core implementation

Candidate A is an executable 129,600-parameter byte-level recurrent prototype:

- [Candidate A](docs/foundation-candidate-a.md): 360-dimensional recurrent state, tied 256-byte embedding/output table, rank-52 recurrent update.
- [Candidate B](docs/foundation-candidate-b.md): alternative 129,600-parameter comparison candidate with a full-rank recurrent transition and content-addressed episodic state memory. Candidate B is an experimental comparator, not a replacement for the user's A-core lineage.

Candidate A's current trainable tensors are:
- E: 256 × 360 = 92,160 parameters, shared by input embedding and output projection.
- B: 52 × 360 = 18,720 parameters.
- A: 360 × 52 = 18,720 parameters.
- Total: exactly 129,600.

The core's existence and exact count do not prove it is an optimal AGI core. Its capabilities and bottlenecks must be measured before expansion decisions are frozen.

See [A core parameter contract](docs/foundation-129600.md).

## Cognitive benchmark scaffold

[Benchmark V0](docs/cognitive-benchmark-v0.md) adds deterministic prompt/completion generators for delayed retrieval, held-out Boolean composition, explicit causal interventions, grid path planning, and selective unknown answers. It is a synthetic task scaffold only; benchmark competence is not evidence of AGI.

## Research continuity

- [Research context transfer and UAGI-001/002 record (2026-12-08)](docs/research/CONTEXT-TRANSFER-2026-12-08.md): consolidated research decisions, mathematical assumptions, simulation results, limitations, open questions, and next experiments.

## Implementation

- `src/agi_ai/foundation.py`: Candidate A core prototype.
- `src/agi_ai/foundation_memory.py`: Candidate B comparison prototype.
- `src/agi_ai/benchmark.py`: deterministic cognitive task generators.
- `scripts/train_task_model.py`: task-conditioned supervised trainer and greedy exact-match evaluator.
- `scripts/train_byte_lm.py`: local byte-level language-model training harness.
- `tests/`: parameter, forward-path, gradient, streaming, memory, and benchmark protocol tests.
- `.github/workflows/ci.yml`: automated test and lint checks.

Install a PyTorch build appropriate for your OS and accelerator first. For CPU-only Linux, use `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`; then install the project tooling with `python -m pip install -e ".[dev]"`. For GPU training, select the matching PyTorch wheel from the official PyTorch installation selector.

## Research rules

1. Count every unique trainable scalar, including embeddings, biases, normalization parameters, learned initial states, adapters, routing, memory, and auxiliary heads.
2. A parameter is counted once only when the exact same storage is shared in forward and backward computation.
3. No hidden trainable parameters in tokenizers, optimizers, external services, pretrained models, or runtime dependencies.
4. Distinguish design hypothesis, runnable implementation, trained checkpoint, passing test, and demonstrated capability.
5. Use held-out compositions, domains, environments, interventions, counterfactuals, and mechanism shifts; include matched baselines, ablations, multiple seeds, and uncertainty.
6. Report parameter count, active parameters, compute, memory, latency, throughput, data exposure, and measured capabilities separately.
7. A larger parameter budget is a capacity allowance, not evidence of better reasoning or general intelligence.

## Current status

Candidate A and B have runnable PyTorch forward paths, exact 129,600-parameter assertions, and initial contract tests. The A-Expanded 129.6M architecture, expansion allocation, training runs, and capability results are not yet implemented or established. No benchmark performance or AGI capability is claimed.
