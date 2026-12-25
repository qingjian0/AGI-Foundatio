# Candidate C v5.2 — 30-cell failure analysis and v5.2.1 protocol

Date: 2026-12-17

## Scope

This report analyzes workflow run 49863342197 on commit b715325d46eb9d507d0e3a7d776ef38ccd2a0b7d. All 30 model-seed × dataset-seed cells completed and uploaded reports. The aggregate artifact is 17042222228. Every cell used exactly 129,600 trainable parameters and 400 optimizer updates.

The task is synthetic byte-level two-component-key associative retrieval. Results do not establish natural-language retrieval, semantic memory, planning, general reasoning, or AGI capability.

## Aggregate results

| Fact count | Mean OOD exact match | Minimum per-cell | Cells below gate |
|---:|---:|---:|---:|
| 4 | 100.000% | 100.000% | 0 / 30 |
| 8 | 99.583% | 93.750% | 2 / 30 |
| 16 | 99.635% | 98.438% | 0 / 30 |
| 32 | 98.906% | 96.094% | 0 / 30 |
| 64 | 92.266% | 83.984% | 7 / 30 |

The 8-fact per-cell gate is 95%; the 64-fact per-cell gate is 90%. The aggregate mean alone therefore overstates reliability at the capacity boundary.

Query-type means:
- untouched-key queries: 95.344%, minimum cell 90.351%;
- updated-key queries: 99.167%, minimum cell 95.000%.

All 30 cells achieved 100% train exact match. Parameter budget, split disjointness, and learned-vs-control margin gates passed. Learned retrieval substantially outperformed shuffled-value and latest-slot controls. The overall workflow correctly remains failed because the per-cell 8- and 64-fact acceptance gates did not pass.

## Failed cells

The following cells failed at least one per-cell fact-count gate:

| Model seed | Dataset seed | 64-fact exact | 8-fact exact |
|---:|---:|---:|---:|
| 29 | 20261221 | 89.063% | 100.000% |
| 101 | 20261221 | 84.766% | 93.750% |
| 113 | 20261222 | 92.188% | 93.750% |
| 127 | 20261221 | 89.063% | 100.000% |
| 149 | 20261221 | 89.453% | 100.000% |
| 149 | 20261222 | 89.063% | 100.000% |
| 149 | 20261223 | 89.844% | 100.000% |
| 173 | 20261221 | 83.984% | 100.000% |

This is eight rows because the same cell may fail the 64-fact gate while the two 8-fact failures are separate. Seven cells fail 64-fact; two fail 8-fact.

## Interpretation

1. The model learns the training maps perfectly; the limiting behavior is OOD retrieval under larger memory maps, not basic optimization failure.
2. The sharpest degradation is at 64 facts. Increasing update count is a testable intervention, not a proven fix.
3. The 8-fact misses are concentrated in two cells, including one cell that also has the weakest 64-fact result.
4. The strong average at 4–32 facts is not enough to accept the module as stable across seeds.
5. The exact 129,600-parameter module remains an experimental memory component, not the 97.632M AGI-100M base model.

## v5.2.1 confirmatory protocol

Keep the architecture, 129,600 parameter budget, task generator, split rules, controls, and current gates unchanged.

### A. New-data-seed confirmation
- Add dataset seeds 20261224 and 20261225.
- Run all 10 existing model seeds at 400 updates on both new dataset seeds.
- This creates 20 independent confirmation cells and reduces dependence on the three original data seeds.

### B. Targeted optimization curve
- Re-run the eight listed failed cells at 600 and 800 updates.
- Keep the original 400-update reports as paired baselines.
- Report whether higher updates improve 64-fact retrieval without degrading 4/8/16/32-fact performance or query-type subgroups.

### C. Acceptance
- Preserve the 4/8/16/32-fact >=95% per-cell gate.
- Preserve the 64-fact >=90% per-cell gate.
- Preserve >=90% for every query-type and fact-count subgroup.
- Preserve exact 129,600 trainable parameters, 100% train fit, split disjointness, and >=50 percentage-point learned-vs-control margins.
- Report every cell, every fact-count subgroup, query-type subgroup, and map-clustered 95% intervals.
- Do not change gates after observing results. If 800 updates still fail, investigate capacity/representation and optimizer schedule as separate preregistered ablations rather than silently selecting the best seed.

## Reproducibility references

- Workflow run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/49863342197
- Aggregate artifact: 17042222228
- Branch commit: b715325d46eb9d507d0e3a7d776ef38ccd2a0b7d
