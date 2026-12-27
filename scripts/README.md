# Script map

> 来自 [PR #119](https://github.com/qingjian0/AGI-Foundatio/pull/119) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

This directory has 220 Python files plus two other tracked files. It contains general entry points alongside many one-question research probes. Choose an entry point from its protocol document and workflow; do not treat every file as a supported user command.

## Data and provenance

- `export_hf_dataset.py`: stage a pinned upstream dataset revision.
- `prepare_corpus.py`: apply corpus preparation policy and build a release candidate.
- `validate_corpus_plan.py`, `validate_source_review_decisions.py`, `audit_corpus_staging.py`, `corpus_provenance.py`: validate source decisions, quotas, staging, and provenance.
- `domain_labels.py`, `enrich_arxiv_categories.py`, `enrich_pubmed_mesh.py`: taxonomy and metadata tools.

Use these only with the corresponding files in `corpus/` and the source-review docs. A registry entry or downloaded source is not an approval.

## Existing training entry points

- `train_byte_lm.py`: Foundation A/B next-byte training.
- `train_task_model.py`, `run_task_experiments.py`: Foundation A/B on the synthetic cognitive task scaffold.
- `train_agi_10m_candidate.py`, `run_agi_10m_matched_matrix.py`: 10M candidate and matched-matrix research paths.
- `train_agi_100m_linear_attention.py`: manifest-selected 100M/ANC trainer.
- `train_anc_evidence_address.py`: small ANC evidence-address training experiment.

Each path has its own data, checkpoint, scale, and claim limits. Consult the relevant docs before interpreting output as a training result or capability claim.

## Evaluation and profiling

- `evaluate_native_model_capabilities.py`: shared synthetic capability diagnostics.
- `evaluate_anc_omega_byte.py`: ANC byte evaluator.
- `prepare_ama_bench.py`, `evaluate_ama_bench_retrieval.py`: pinned AMA-Bench preparation and retrieval baselines; not model QA scoring.
- `profile_agi_100m_family_optimizer_step.py`, `profile_agi_100m_transformer_memory_ladder.py`, `benchmark_anc_*.py`, `bench_anc_*.py`: runtime, memory, and numerical experiments.
- `smoke_test_*.py`, `checkpoint_runtime_contract.py`, `verify_anc_100m_gradient_parity.py`: implementation/runtime contracts.

## Exploratory families

- `anc_*.py`: ANC recurrence, memory, replay, numerical, and training probes.
- `jot_*.py`: retrieval/index, memory write, and online update experiments.
- `native_*.py`: broad architecture, memory, state, routing, optimizer, context, and retrieval probes.
- `compile_agi_10m_*_candidates.py`, `generate_agi_10m_family_native_registry.py`, `audit_agi_*.py`: candidate registry and compiler work.

Names indicate a topic, not current support status. Most exploratory scripts should remain close to their research report and workflow until an experiment register identifies a reusable interface.

## Planned directory cleanup

No scripts have been moved by this index. Before moving files into subdirectories, build a path-reference map across workflows, tests, docs, notebooks, and PR branches. Then move only a coherent set in one change and update all callers. Suggested eventual groups are `data/`, `train/`, `evaluate/`, `profile/`, and `research/{anc,jot,native}/`; these are proposals, not current paths.
