# AGI-Foundatio

Research program for a native, general-purpose intelligence architecture, built through falsifiable hypotheses and reproducible experiments.

## Objective

Build toward a system that can learn from experience, form and revise internal representations, reason causally and logically, plan, use language, transfer knowledge across domains, maintain memory, and improve through controlled self-experimentation. The target is local-first execution. No architecture, parameter count, fluent output, unit test, or narrow benchmark is treated as evidence of AGI by itself.

## Version ladder

| Version | Role | Release rule |
|---|---|---|
| **Foundation** | Exactly 129,600 trainable scalar parameters; complete-core research baseline | Exact parameter audit, executable training path, and capability tests pass |
| **Extended** | Exactly 129,600,000 trainable scalar parameters (1,000× Foundation); architecture not yet selected | Exact parameter audit, matched-budget baselines, scaling and ablation tests pass |
| **General** | Cross-domain learning, transfer, continual adaptation, and autonomous task acquisition | Held-out domains and task families pass preregistered thresholds |
| **Complete** | Integrated learning, reasoning, planning, language, memory, and self-improvement | Independent, reproducible evaluation; no single benchmark substitutes for generality |

The two project parameter targets are **129,600** trainable scalars for Foundation and **129,600,000** for Extended (exactly 1,000× Foundation). The numeric choice is inspired by the project's stated reference to *皇极经世书* (Huangji Jingshi Shu). This is a design inspiration, not evidence that a particular architecture or capability follows from the numbers. The Foundation budget has two unselected candidate parameterizations; the Extended budget is currently a target-only contract with no selected architecture or trained checkpoint. Neither number is a claim that a capable model already exists. See the [Extended budget contract](docs/extended-129600000.md) and its [machine-readable registry](parameters/v2.0-extended-129600000/registry.json).

## Foundation research candidates

Two executable parameterizations now satisfy the same exact scalar budget:

- [Candidate A](docs/foundation-candidate-a.md): 360-dimensional recurrent state, tied 256-byte embedding/output table, rank-52 recurrent update.
- [Candidate B](docs/foundation-candidate-b.md): 240-dimensional recurrent state, tied 256-byte embedding/output table, full-rank recurrent transition, and content-addressed episodic state memory.

Neither candidate is selected or validated as generally intelligent. The first research decision is an empirical A/B comparison under matched data, compute, seeds, and baselines. Candidate A/B are byte-level research models, not complete multimodal systems.

See [parameter accounting and promotion contract](docs/foundation-129600.md).

## Cognitive benchmark scaffold

[Benchmark V0](docs/cognitive-benchmark-v0.md) includes deterministic prompt/completion generators for delayed retrieval, held-out Boolean composition, explicit causal interventions, causal identifiability, grid path planning, and selective unknown answers. A task-conditioned supervised trainer and multi-seed runner are implemented. Current one-step CI smoke runs verify pipeline execution only; they do not constitute a controlled capability evaluation or establish AGI.

## Research continuity

- [Research context transfer and UAGI-001/002 record (2026-12-08)](docs/research/CONTEXT-TRANSFER-2026-12-08.md): consolidated research decisions, mathematical assumptions, simulation results, limitations, open questions, and next experiments.

## Implementation

- `src/agi_ai/foundation.py`: Candidate A.
- `src/agi_ai/foundation_memory.py`: Candidate B.
- `src/agi_ai/benchmark.py`: deterministic cognitive task generators, including causal-identifiability tasks.
- `src/agi_ai/training.py`: shared byte-level teacher-forcing loss and autoregressive decoding.
- `src/agi_ai/uagi_018_capability_pilot.py`: matched-budget causal-identifiability training and evaluation pilot.
- `scripts/run_uagi_018_capability_pilot.py`: UAGI-018 CLI entrypoint.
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

## Current status

Candidate A and B have runnable PyTorch forward paths, exact-budget assertions, and initial contract tests. The local byte-LM harness, first synthetic benchmark scaffold, and task-conditioned supervised training/evaluation harness are implemented. CI smoke tests exercise both task-training paths; these are pipeline checks, not trained capability results. No benchmark performance or AGI capability is claimed.
