# AGI-Foundatio

Research program for a native, general-purpose intelligence architecture, built through falsifiable hypotheses and reproducible experiments.

## Objective

Build toward a system that can learn from experience, form and revise internal representations, reason causally and logically, plan, use language, transfer knowledge across domains, maintain memory, and improve through controlled self-experimentation. The target is local-first execution. No architecture, parameter count, fluent output, unit test, or narrow benchmark is treated as evidence of AGI by itself.

## Unified research map

See [the unified AGI research map](docs/research/AGI-RESEARCH-MAP.md) for the consolidated research program, capability definitions, existing experimental evidence, negative results, open hypotheses, and next falsifiable milestones. It distinguishes merged work from open pull requests and unexecuted proposals.

## Version ladder

| Version | Role | Release rule |
|---|---|---|
| **Foundation** | Exactly 129,600 trainable scalar parameters; complete-core research baseline | Exact parameter audit, executable training path, and capability tests pass |
| **Extended** | Expand capacity or computational operators where Foundation demonstrates bottlenecks | Improvements survive matched-budget and ablation tests |
| **General** | Cross-domain learning, transfer, continual adaptation, and autonomous task acquisition | Held-out domains and task families pass preregistered thresholds |
| **Complete** | Integrated learning, reasoning, planning, language, memory, and self-improvement | Independent, reproducible evaluation; no single benchmark substitutes for generality |

The 129,600 figure is the exact trainable-parameter budget of the Foundation baseline, not a universal AGI parameter limit and not a claim that a trained model already exists.

## Foundation research candidates

Two executable parameterizations satisfy the same exact scalar budget:

- [Candidate A](docs/foundation-candidate-a.md): 360-dimensional recurrent state, tied 256-byte embedding/output table, rank-52 recurrent update.
- [Candidate B](docs/foundation-candidate-b.md): 240-dimensional recurrent state, tied 256-byte embedding/output table, full-rank recurrent transition, and content-addressed episodic state memory.

Neither candidate is selected or validated as generally intelligent. They are competing research hypotheses, not architectural commitments. Candidate A/B are byte-level research models, not complete multimodal systems.

See [parameter accounting and promotion contract](docs/foundation-129600.md).

## Cognitive benchmark and training

[Benchmark V0](docs/cognitive-benchmark-v0.md) defines deterministic synthetic tasks for delayed retrieval, Boolean composition, explicit causal interventions, grid planning, and selective unknown answers. The task-conditioned trainer and evaluation harness are implemented; the matched-seed experiment and follow-up diagnostic work are tracked in [PR #3](https://github.com/qingjian0/AGI-Foundatio/pull/3). Its reported negative and narrow positive results are summarized in the [unified research map](docs/research/AGI-RESEARCH-MAP.md).

## Research continuity

- [Research context transfer and UAGI-001/002 record (2026-12-08)](docs/research/CONTEXT-TRANSFER-2026-12-08.md): consolidated research decisions, mathematical assumptions, simulation results, limitations, open questions, and next experiments.

## Implementation

- `src/agi_ai/foundation.py`: Candidate A.
- `src/agi_ai/foundation_memory.py`: Candidate B.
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

## Current status

Candidate A and B have runnable PyTorch forward paths, exact-budget assertions, and initial contract tests. The local byte-LM harness, synthetic benchmark scaffold, and task-conditioned supervised training/evaluation harness are implemented. CI smoke tests are pipeline checks, not trained capability results. No benchmark score or AGI capability is claimed without an exact, reproducible experiment record.
