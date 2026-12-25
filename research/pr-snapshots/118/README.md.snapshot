# AGI-Foundatio

Research program for a native, general-purpose intelligence architecture, built through falsifiable hypotheses and reproducible experiments.

## Objective

Build toward a system that can learn from experience, form and revise internal representations, reason causally and logically, plan, use language, transfer knowledge across domains, maintain memory, and improve through controlled self-experimentation. The target is local-first execution. No architecture, parameter count, fluent output, unit test, or narrow benchmark is treated as evidence of AGI by itself.

## Current research line

The active integrated research line is **ANC-Ω**, a roughly 100M-parameter candidate with explicit recurrent state, memory traces, and a local training path. Its model and training contracts, evidence, limitations, and promotion order are documented in [ANC-Ω mainline](docs/anc-omega-mainline.md).

The current evidence supports implementation and execution claims, not a formal-pretraining or general-capability claim. The formal corpus release is still gated on source review and approval; matched held-out training and capability evidence are required before promotion.

The earlier **Foundation** architecture remains an exact-budget research baseline: 129,600 trainable scalar parameters. Candidate A and Candidate B are retained for reference and comparison; they are not the current integrated line and neither has been validated as generally intelligent.

- [Repository map and evidence stages](docs/REPOSITORY-MAP.md)
- [Foundation budget and promotion contract](docs/foundation-129600.md)
- [Candidate A](docs/foundation-candidate-a.md)
- [Candidate B](docs/foundation-candidate-b.md)
- [Cognitive Benchmark V0](docs/cognitive-benchmark-v0.md), a synthetic task scaffold

## Implementation

- `src/agi_ai/anc_omega.py`: current integrated ANC-Ω model.
- `scripts/train_agi_100m_linear_attention.py`: manifest-selected training entry point for ANC and the original ELU+1 baseline.
- `scripts/anc_certified_scan.py`: independent numerical oracle for the ANC recurrence.
- `src/agi_ai/foundation.py` and `src/agi_ai/foundation_memory.py`: earlier exact-budget Candidate A/B implementations.
- `tests/`: model, memory, training, replay, numerical, and benchmark contracts.
- `.github/workflows/`: CI and experiment automation; a passing workflow is pipeline evidence, not capability evidence.
- `corpus/`, `parameters/`, `experiments/`, and `reports/`: source/mixture records, architecture specifications, experiment artifacts, and generated outputs. See the [repository map](docs/REPOSITORY-MAP.md) for directory responsibilities.

Install a PyTorch build appropriate for your OS and accelerator first. For CPU-only Linux, use `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`; then install the project tooling with `python -m pip install -e ".[dev]"`. For GPU training, select the matching PyTorch wheel from the official PyTorch installation selector.

## Research rules

1. Count every trainable scalar, including embeddings, biases, normalization parameters, learned initial states, adapters, and auxiliary heads.
2. A parameter is counted once only when the exact same storage is shared in forward and backward computation.
3. No hidden trainable parameters in tokenizers, optimizers, external services, pretrained models, or runtime dependencies.
4. Distinguish design hypothesis, runnable implementation, trained checkpoint, passing test, and demonstrated capability.
5. Use held-out compositions, domains, environments, interventions, counterfactuals, and mechanism shifts; include parameter-matched baselines, ablations, multiple seeds, and uncertainty.
6. Performance targets (including local deployment, TTFT, and sustained single-request throughput) are engineering goals until measured on named hardware and workloads.

## Current status

ANC-Ω has a runnable integrated implementation and trainer, with numerical, streaming, replay, and execution contracts recorded in the mainline document. Existing workflow results include both passing and failing exploratory runs; neither should be summarized as a general capability score. Formal pretraining, approved-release training, and broad capability validation have not been established. See [ANC-Ω mainline](docs/anc-omega-mainline.md) and the [repository map](docs/REPOSITORY-MAP.md) for scope and evidence distinctions.
