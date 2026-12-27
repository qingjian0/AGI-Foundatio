# Repository maintenance plan

> 来自 [PR #119](https://github.com/qingjian0/AGI-Foundatio/pull/119) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

This plan organizes the existing repository without selecting an architecture for the restarted project. No source, data, report, workflow, or experiment has been moved or deleted by this plan.

## Current static facts

Snapshot: `main` at `41fe097dd14ac163b68bfb0d02e9feddd0bd808b`, checked 2026-12-24.

- 220 Python files under `scripts/`.
- 177 workflow YAML files.
- Static scan finds 204 distinct `scripts/*.py` paths referenced by workflow files; 16 scripts have no direct workflow-file reference. They may be manual entry points or called by other code, so this is a review list, not an unused-file list.
- Workflow event keys overlap: 175 define `push`, 20 define `pull_request`, 10 define `workflow_dispatch`.
- 26 workflow files contain a `paths` filter.
- 103 define `timeout-minutes`; 175 define explicit `permissions`.
- The GitHub API reports 57 open PRs: 46 draft, 11 non-draft, 27 target `main`, 30 target another branch.

These counts are an initial structural scan. They do not establish actual branch reachability, Actions billable time, workflow necessity, or script deadness.

## Phase 1 — Stable navigation

**Done on the documentation branch in PR #119:**

- New root README framing and links.
- [Repository index](REPOSITORY-INDEX.md).
- [Script map](../scripts/README.md).
- [Experiment specification guide](../experiments/README.md).
- [Report index](../reports/README.md).
- [Dated project audit](PROJECT-AUDIT-2026-12-24.md), including complete PR and corpus-source tables.

These additions label existing implementation and do not claim a model has been selected.


### Scripts with no direct workflow text reference

These 16 files need import/call-site and manual-command review before any status decision:

- `scripts/anc_counterfactual.py`
- `scripts/anc_counterfactual_train.py`
- `scripts/anc_next_byte_smoke.py`
- `scripts/anc_stage_evidence.py`
- `scripts/anc_tree_scan.py`
- `scripts/benchmark_anc_100m_serial_adjoint_training.py`
- `scripts/benchmark_anc_adjoint_training.py`
- `scripts/benchmark_jot_resident_ivf.py`
- `scripts/checkpoint_runtime_contract.py`
- `scripts/corpus_provenance.py`
- `scripts/domain_labels.py`
- `scripts/enrich_arxiv_categories.py`
- `scripts/enrich_pubmed_mesh.py`
- `scripts/native_byte_compete.py`
- `scripts/native_patch_compete.py`
- `scripts/native_uncertainty_byte_compete.py`

## Phase 2 — Script/workflow reference register

Create a generated inventory with one row per workflow and script:

`path | purpose | workflow trigger | branch/path filters | referenced scripts/tests | documentation | latest run | evidence status | owner/next decision`

For the 16 scripts without direct workflow references, inspect imports and documented commands before assigning a status. Also check script references from tests, notebooks, docs, and other scripts; workflow references alone are not a complete call graph.

## Phase 3 — PR dependency triage

Use the base-branch graph before changing PR states:

1. Keep PRs that target main and are still relevant in reviewable form.
2. Rebase or retarget stacked PRs only after their parent branch is resolved.
3. For branches whose result is already captured in main or superseded, close with a short reason and preserve any useful result link.
4. Separate implementation contracts from architecture/capability claims.
5. Do not merge a whole chain merely to reduce the open count; each change still needs the applicable review and checks.

The complete PR numbers, titles, and `head → base` pairs are in the audit appendix.

## Phase 4 — Workflow consolidation

Do not bulk-delete workflows. For each workflow, determine:

- whether it protects a mainline contract or records a one-off research result;
- whether `push` and PR branch filters include `main` or only a research branch;
- whether an existing path filter is correct and complete;
- whether a common installation/test/profile job can be extracted with `workflow_call`;
- whether expensive runs need explicit manual dispatch or concurrency limits;
- whether the workflow's outputs are retained and linked to a report.

Candidate consolidation order:

1. standardize shared setup, pinned dependencies, permissions, timeouts, and artifact naming;
2. group small contract checks into a small number of CI workflows by stable subsystem;
3. keep high-cost architecture and retrieval research jobs separately dispatchable;
4. apply path filters only after confirming that every relevant source/config/test change still triggers the required gate;
5. preserve historical run URLs and result artifacts when replacing a workflow.

## Phase 5 — Script layout

Keep the current paths until Phase 2 is complete. Then, if the call graph supports it, move coherent groups to:

- `scripts/data/`
- `scripts/train/`
- `scripts/evaluate/`
- `scripts/profile/`
- `scripts/research/anc/`
- `scripts/research/jot/`
- `scripts/research/native/`

For each move, update workflow commands, tests, docs, notebook paths, package imports, and open PRs. Prefer one family per PR with path checks and a migration note. Do not move a one-off probe just because its filename has a prefix.

## Phase 6 — Research status and release hygiene

- Keep experiment configuration in `experiments/`, machine-readable reports in `reports/`, protocols/results in `docs/research/`, and reusable implementation in `src/`.
- Every report should identify the source commit, exact configuration/data hashes, run URL, seeds, device, and evidence stage.
- Keep proposed corpus, staged data, and approved release states distinct.
- Resolve the repository license and third-party data/code terms before claiming a reusable open-source release.
- Add an explicit status index for current, superseded, and historical research docs; do not delete earlier reports.

## Acceptance criteria for repository cleanup

The cleanup is complete when a new contributor can answer from the repository alone:

1. What is the current project goal?
2. Which model or experiment is actually being run, and is it selected or merely exploratory?
3. Which command produces each reported result?
4. Which exact config, data release, source commit, seed, and workflow run produced it?
5. Which workflows are required for main and which are optional research jobs?
6. Which PRs are independent, stacked, superseded, or awaiting evidence?
7. Which code and data are licensed for redistribution and reuse?

Until those are answered, preserve files and results while labeling uncertainty.
