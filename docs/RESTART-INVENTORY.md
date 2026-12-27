# Initial repository inventory against the restarted project goal

> 来自 [PR #119](https://github.com/qingjian0/AGI-Foundatio/pull/119) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

**Snapshot:** default branch `main`, commit `41fe097dd14ac163b68bfb0d02e9feddd0bd808b`, checked 2026-12-24. Counts are a filename-level inventory, not a quality review.

## Summary

The repository has substantial architecture, memory, data, and training research. The current tree does not yet contain a clear first-class evaluation of deep programming or mathematical reasoning.

| Area | Snapshot | Initial reading |
|---|---:|---|
| Python source modules | 17 | Reusable components span Foundation, ANC, retrieval, and model families |
| Experiment/training scripts | 222 | Many independent entry points; each needs an evidence and maintenance status |
| Test files | 49 | Broad implementation and pipeline contracts; passing tests do not by themselves measure intelligence |
| Documentation files | 65 | Multiple generations and dated reports need a current index |
| GitHub workflows | 177 | 133 names begin with `native-`, 21 with `anc-`, and 15 with `jot-`; automation surface is large |

Counts include the checked-in tree at the snapshot commit and may change on later revisions.

## What directly supports the new first focus

The repository has a synthetic task scaffold and a supervised runner:

- `docs/cognitive-benchmark-v0.md` defines delayed retrieval, Boolean composition, causal intervention, grid planning, and selective unknown tasks.
- `scripts/train_task_model.py` and `scripts/run_task_experiments.py` train/evaluate Foundation A/B on that scaffold.
- `docs/task-training-harness.md` describes the runner and explicitly notes limitations such as small synthetic data, greedy decoding, and incomplete metrics.
- `scripts/evaluate_native_model_capabilities.py` reuses the synthetic tasks for checkpoint diagnostics.

This is useful evaluation infrastructure, but it does **not** directly test code comprehension, specification-driven implementation, debugging from counterexamples, mathematical derivation, proof validity, or discovery of useful new algorithms. The five existing task families are not a first code-and-mathematics benchmark.

The repository includes code and math implementation research, but the presence of those files is not evidence that a trained system understands code or mathematics. In particular, a workflow can establish that a pipeline ran without establishing the intended capability.

## Existing research should be sorted by evidence and relevance

Do not delete or promote work based on directory names alone. For each experiment family, record:

- connection to the code-and-mathematics goal;
- hypothesis and evaluation question;
- canonical implementation and duplicate/obsolete entry points;
- data and split provenance;
- trained checkpoint and run artifact, if any;
- controls, seeds, compute, and metrics;
- result status: proposed, implemented, contract checked, pilot, replicated, or capability demonstrated;
- decision: maintain, consolidate, archive as historical, or revisit.

Architecture and throughput studies may remain valuable enabling research. They should be distinguished from direct evidence of code or mathematics capability.

## First cleanup sequence

1. Add one index of canonical code, evaluations, data, experiments, reports, and workflows.
2. Build an experiment register from existing reports and artifacts; mark missing provenance rather than filling it by inference.
3. Separate direct code/math evaluation from enabling architecture and infrastructure experiments.
4. Identify duplicate workflows and scripts, then propose a consolidation map. Preserve historical evidence and do not delete artifacts until the map is reviewed.
5. Design the first code/math evaluation only after this evidence inventory is complete. Include held-out problem structures, explicit specifications, proof or executable checks, and failure analysis.

This inventory is a starting point for the audit, not a full review of 222 scripts or 177 workflows. No architecture or corpus is selected by it.
