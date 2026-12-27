# Repository index

> 来自 [PR #119](https://github.com/qingjian0/AGI-Foundatio/pull/119) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

This page is the navigation map for the repository as it exists on `main`. The restarted project goal is proposed in [PROJECT-CHARTER.md](PROJECT-CHARTER.md); until that proposal is reviewed and merged, architecture work below is inventory, not an endorsed roadmap.

## Start here

1. [Root README](../README.md): short project description, current repository status, evidence standard, install.
2. [Project charter](PROJECT-CHARTER.md): proposed code-and-mathematics focus.
3. [Dated project audit](PROJECT-AUDIT-2026-12-24.md): history, evidence state, corpus, architecture lines, PR register, and identified gaps.
4. [Repository maintenance plan](REPOSITORY-MAINTENANCE-PLAN.md): proposed, non-destructive cleanup order.

## Current research documents

| Topic | Start with | Scope |
|---|---|---|
| Foundation parameter budget | [foundation-129600.md](foundation-129600.md) | Exact parameter counting and promotion contract |
| Foundation A/B | [Candidate A](foundation-candidate-a.md), [Candidate B](foundation-candidate-b.md) | Two exact-budget byte-level research candidates |
| Synthetic cognitive tasks | [cognitive-benchmark-v0.md](cognitive-benchmark-v0.md) | Five small deterministic task families and their limits |
| Task training | [task-training-harness.md](task-training-harness.md) | Supervised runner for Foundation and synthetic tasks |
| Byte LM training | [training-harness.md](training-harness.md) | Local next-byte training path and limitations |
| 10M families | [10M validation report](research/AGI-10M-1000-ARCHITECTURE-VALIDATION-V2.md) | Registry coverage and three reference prototypes |
| 100M/ANC | [ANC-Ω mainline](anc-omega-mainline.md) | Integrated code, promotion gates, and evidence boundaries |
| Corpus policy | [corpus/README](../corpus/README.md) | Source, rights, provenance, and release requirements |
| Data work | [docs/data/](data/) | Registry acquisition, taxonomy, source review, metadata enrichment |

## Code map

The package in `src/agi_ai/` contains several different asset types:

- Foundation: `foundation.py`, `foundation_memory.py`.
- Synthetic tasks and retrieval evaluation: `benchmark.py`, `ama_bench.py`.
- 10M architecture references/compilers: `scale10m.py`, `transformer_family.py`, `ssm_family.py`, `rwkv_family.py`, `linear_attention_family.py`.
- ANC recurrent model and numerical path: `anc_omega.py`, `anc_error_bounds.py`.
- ANC evidence retrieval: `anc_evidence_bank.py`, `anc_evidence_ivf.py`, `anc_persistent_traversal.py`.
- Separate CPU retrieval component: `jot_resident_ivf.py`.

A family reference is not an exact reproduction of the external architecture named in its file or candidate metadata. A registered candidate is not necessarily compiled. A passing contract is not a capability result. See the audit's module-by-module appendix for the recorded boundaries.

## Research records and artifacts

- `docs/research/`: dated protocols, audits, and result narratives. It contains several versioned architecture updates; read the most recent relevant report and check its stated branch/commit before treating it as current.
- `experiments/architecture-search/`: machine-readable candidate definitions, registries, and some comparison inputs. These files are not all trained model results.
- `reports/`: compact JSON audit, parity, readiness, throughput, and acceptance artifacts. See [reports/README.md](../reports/README.md).
- `parameters/`: exact-budget parameter registry.
- `corpus/`: source policy and proposed corpus manifests. The current proposed mixture is not an approved release.
- `versions/`: version notes.

## Scripts and automation

- [Script map](../scripts/README.md): separates data, training, evaluation, profiling, and exploratory families.
- `tests/`: contracts and unit tests, grouped by filename/topic. Tests show tested behavior, not broad capability.
- `.github/workflows/`: CI and experiment automation. There are 177 workflow files; inspect each workflow's branch/path filters and run record before treating it as an active required check.

## Status labels used in this repository

When summarizing an item, use one of: proposed, implemented, contract checked, pilot measured, replicated, or capability demonstrated. Record the exact source commit, data/config hash, run URL, seed, and limits. If any field is unavailable, say so.
