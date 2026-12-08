# AGI-Foundatio

Research program for a native, general-purpose intelligence architecture, built through falsifiable hypotheses and reproducible experiments.

## Objective

Build toward a system that can learn from experience, form and revise internal representations, reason causally and logically, plan, use language, transfer knowledge across domains, maintain memory, and improve through controlled self-experimentation. The target is local-first execution. No architecture, parameter count, fluent output, unit test, or narrow benchmark is treated as evidence of AGI by itself.

## Model scale ladder

The project's primary model-size targets are now:

| Stage | Target trainable parameters | Role | Release rule |
|---|---:|---|---|
| **Foundation** | **0.1B = 100,000,000** | Primary baseline; integrated core learning, representation, reasoning, planning, language, and memory | Exact parameter audit, executable end-to-end training, reproducible capability evaluation |
| **Extended** | **1B = 1,000,000,000** | Higher-capacity model for richer memory, deeper reasoning, broader data, and cross-domain transfer | Demonstrated gains over 0.1B under controlled data/compute comparisons and ablations |
| **General** | Based on 1B; scale further only with evidence | Cross-domain learning, transfer, continual adaptation, and autonomous task acquisition | Held-out domains and task families pass preregistered thresholds |
| **Complete** | Capability-defined; not parameter-count-defined | Integrated learning, reasoning, planning, language, memory, and self-improvement | Independent, reproducible evaluation; no single benchmark substitutes for generality |

Parameter counts refer to unique trainable model scalars. Shared tensors are counted once only when the same storage is used in forward and backward computation. Optimizer states, activations, caches, frozen external assets, and runtime memory are reported separately. See [model scale policy](docs/model-scale-policy.md).

### Legacy micro-prototype

The existing **129,600-parameter** Candidate A/B implementations are retained as lightweight architecture and experiment prototypes. They are not the new Foundation-scale model and must not be described as 0.1B models. Their results may inform design choices, but every proposed scaling step must be re-audited and re-evaluated at the target scale.

## Foundation research candidates

Two executable micro-prototype parameterizations are documented:

- [Candidate A](docs/foundation-candidate-a.md): 360-dimensional recurrent state, tied 256-byte embedding/output table, rank-52 recurrent update.
- [Candidate B](docs/foundation-candidate-b.md): 240-dimensional recurrent state, tied 256-byte embedding/output table, full-rank recurrent transition, and content-addressed episodic state memory.

Neither candidate is selected or validated as generally intelligent. They are small research probes, not direct 0.1B architecture specifications. Any scaled successor must preserve explicit parameter accounting and be compared under matched data, compute, seeds, and baselines.

See [legacy 129,600-parameter prototype contract](docs/foundation-129600.md).

## Cognitive benchmark scaffold

[Benchmark V0](docs/cognitive-benchmark-v0.md) adds deterministic prompt/completion generators for delayed retrieval, held-out Boolean composition, explicit causal interventions, grid path planning, and selective unknown answers. It is a synthetic task scaffold only; no model has yet been trained or scored on it. The current byte-LM trainer is not a task-conditioned supervised trainer.

## Research continuity

- [Research context transfer and UAGI-001/002 record (2026-12-08)](docs/research/CONTEXT-TRANSFER-2026-12-08.md): consolidated research decisions, mathematical assumptions, simulation results, limitations, open questions, and next experiments.

## Implementation

- `src/agi_ai/foundation.py`: Candidate A micro-prototype.
- `src/agi_ai/foundation_memory.py`: Candidate B micro-prototype.
- `src/agi_ai/benchmark.py`: deterministic cognitive task generators.
- `scripts/train_task_model.py`: task-conditioned supervised trainer and greedy exact-match evaluator.
- `scripts/train_byte_lm.py`: local byte-level language-model training harness for either candidate.
- `tests/`: parameter, forward-path, gradient, streaming, memory, and benchmark protocol tests.
- `.github/workflows/ci.yml`: automated test and lint checks.

Install a PyTorch build appropriate for your OS and accelerator first. For CPU-only Linux, use `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`; then install the project tooling with `python -m pip install -e ".[dev]"`. For GPU training, select the matching PyTorch wheel from the official PyTorch installation selector.

## Research rules

1. Count every trainable scalar, including embeddings, biases, normalization parameters, learned initial states, adapters, and auxiliary heads.
2. A parameter is counted once only when the exact same storage is shared in forward and backward computation.
3. No hidden trainable parameters in tokenizers, optimizers, external services, pretrained models, or runtime dependencies.
4. Distinguish design hypothesis, runnable implementation, trained checkpoint, passing test, and demonstrated capability.
5. Use held-out compositions, domains, environments, interventions, counterfactuals, and mechanism shifts; include parameter-matched baselines, ablations, multiple seeds, and uncertainty.
6. Performance targets (including local deployment, TTFT, and sustained single-request throughput) are engineering goals until measured on named hardware and workloads.
7. A larger parameter budget is a capacity allowance, not evidence of better reasoning or general intelligence. Report parameters, training compute, inference compute, data exposure, and measured capabilities separately.

## Current status

Candidate A and B have runnable PyTorch forward paths, exact 129,600-parameter assertions, and initial contract tests. The local byte-LM harness, first synthetic benchmark scaffold, and task-conditioned supervised training/evaluation harness are implemented. CI smoke tests exercise both task-training paths; these are pipeline checks, not trained capability results. The 0.1B and 1B target architectures, training runs, and capability results are not yet implemented or established. No benchmark performance or AGI capability is claimed.
