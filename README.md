# AGI-Foundatio

An open-source research project to build an intelligent system, beginning with deep, verifiable understanding of code and mathematics.

## Project goal

The long-term goal is a system capable of using what is known to reason about what is not yet known: proposing conjectures, algorithms, and explanations; checking them with proofs, code, and experiments; and correcting its approach when it fails. The ambition is human-expert-level ability and, eventually, performance beyond the best human experts.

The first focus is code and mathematics. The project should demonstrate understanding through unfamiliar problems, transfer, rigorous checks, and reproducible results. Fluent answers, benchmark scores, model size, and passing tests alone are not proof of intelligence.

Read the [project charter](docs/PROJECT-CHARTER.md) for the current goal and research principles. See the [repository index](docs/REPOSITORY-INDEX.md) for navigation, the [deep audit](docs/PROJECT-AUDIT-2026-12-24.md) for current evidence and gaps, and the [maintenance plan](docs/REPOSITORY-MAINTENANCE-PLAN.md) for the non-destructive cleanup sequence.

## Repository status

This repository contains several generations of architecture, memory, training, and benchmark research. The work includes Foundation candidates, ANC-related implementations, corpus and training tools, architecture experiments, notebooks, and many GitHub workflows.

The existence of an implementation or a passing experiment does not mean that it has been selected for the restarted project direction. We are first inventorying the existing work and its evidence against the project charter. Until that review is complete, treat existing architectures and results as research material, not as a settled roadmap.

- `src/agi_ai/`: reusable model and research components.
- `scripts/`: experiment, training, evaluation, and data tools.
- `tests/`: code and interface contracts.
- `docs/` and `docs/research/`: design notes, protocols, and results.
- `experiments/`, `parameters/`, `corpus/`, and `reports/`: machine-readable configurations, manifests, and artifacts.
- `.github/workflows/`: automated checks and experiment runs.

## Evidence standard

Keep these claims distinct:

1. **Proposed**: a hypothesis or design.
2. **Implemented**: code exists.
3. **Checked**: a stated contract or test passes.
4. **Piloted**: a limited run reports its setup and result.
5. **Replicated**: the result holds across the specified controls and repetitions.
6. **Demonstrated**: the capability claim is supported by suitable held-out evaluation.

A smoke test shows that a path executes. It does not show that a model learned a capability. Report failures, limitations, data exposure, compute, and code revision with results.

## Install

Install a PyTorch build appropriate for your OS and accelerator first. For CPU-only Linux, use `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`; then install project tooling with `python -m pip install -e ".[dev]"`. For GPU training, select the matching PyTorch wheel from the official PyTorch installation selector.
