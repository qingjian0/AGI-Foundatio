# Candidate C v5.2.1 interim checkpoint — 2026-12-17

## Run identity

- Workflow run: `49963418646`
- Workflow: Candidate C v5.2.1 seed confirmation and update curve
- Experiment design: 20 new-seed confirmation cells plus 24 targeted update-curve cells (44 expected cells)
- Trainable parameter budget per cell: 129,600
- Required thresholds remain those frozen in the workflow; no post-hoc threshold changes.

## First completed cell inspected

- Model seed: 43
- Dataset seed: 20261224
- Optimizer updates: 400
- Artifact: `17076570838`
- Artifact name: `explicit-kv-v5-2-1-cell-43-20261224-400`
- Artifact size: 506,825 bytes
- Trainable parameters: exactly 129,600
- Training examples: 1,488
- OOD examples: 496
- Training exact match: 100% (1,488/1,488)
- Training fit gate: passed
- Train/OOD pair intersection: 0
- Train/OOD schedule-signature intersection: 0

### OOD results for this cell

| Metric | Exact match |
|---|---:|
| Overall OOD | 97.379% |
| 4 facts | 100.000% |
| 8 facts | 100.000% |
| 16 facts | 98.438% |
| 32 facts | 99.219% |
| 64 facts | 95.703% |
| Untouched-key queries | 97.149% |
| Updated-key queries | 100.000% |

Control margins:
- Learned vs shuffled-values control: +97.379 percentage points micro exact match.
- Learned vs latest-slot control: +93.347 percentage points.
- Learned vs permuted-values control: +92.944 percentage points.
- Learned model won all 20 OOD maps against each reported control in this cell.

This cell passes the per-cell thresholds currently encoded in the workflow. It is one cell only; it is not a multi-seed confirmation, aggregate confidence interval, or architecture selection result.

## Run status at checkpoint

At the time of inspection, the GitHub job-list wrapper returned its first page of 30 jobs. Within that returned page:
- validation: completed successfully;
- 1 training cell: completed successfully;
- 8 training cells: in progress;
- 21 training cells: queued.

The workflow matrix defines 44 cells. The jobs endpoint used for this snapshot exposes only the first page, so the counts above describe the returned page and must not be presented as a complete 44-cell census. No aggregate artifact was available at this checkpoint.

## Interpretation

The first new-seed cell is encouraging and clears the frozen cell-level gates, including the 64-fact OOD subgroup. The earlier v5.2 experiment had failures concentrated in 8- and 64-fact cases; this first v5.2.1 cell does not reproduce those failures. Confirmation requires the remaining cells and the workflow's aggregate gate. The task remains synthetic byte-level associative retrieval and does not establish natural-language memory, planning, general reasoning, or AGI.

## Next decision rule

1. Wait for all 44 cells and aggregate report.
2. Verify all 20 new-seed 400-update cells against the original gates.
3. Verify each of the 8 targeted failure combinations has a fully passing 600- or 800-update curve.
4. Inspect per-fact, per-query, per-map results and clustered confidence intervals.
5. If any gate fails, classify the failure by seed, fact count, query type, and update count; preserve the original thresholds and design the next controlled experiment.


## Full aggregate result — 2026-12-19

The complete v5.2.1 aggregate is now available from workflow [50349509497](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50349509497), artifact `17289333378` (`explicit-kv-v5-2-1-aggregate`). The workflow concluded **failure at the experiment gate**; the aggregate artifact is present and reports `status=failed`. This is a metric-gate failure, not a missing-cell or infrastructure failure.

- 44 expected cells are represented: 20 new-seed confirmation cells and 8 targeted update curves at 400/600/800 updates.
- All 20 new-seed cells completed. 17/20 passed every frozen gate. Three cells missed only the 64-fact OOD exact-match threshold: model seed 127 with dataset seed 20261224; model seed 173 with dataset seed 20261224; model seed 197 with dataset seed 20261225.
- Five of eight targeted curves were rescued at 600 or 800 updates. Three did not clear all gates at any tested update count:
  - `101:20261221`: 4/8/16/32 aggregate fact gate and 64-fact gate remained below threshold through 800 updates.
  - `113:20261222`: 4/8/16/32 aggregate fact gate remained below threshold through 800 updates.
  - `173:20261221`: 64-fact gate remained below threshold through 800 updates.
- The map-clustered 64-fact OOD exact-match mean was 93.4375%, with 95% CI [92.3047%, 94.3945%]. This aggregate mean does not override the per-cell gate failures.
- The 4-fact mean was 100%; 8-fact mean 99.8438%; 16-fact mean 99.4531%; 32-fact mean 98.7891%.

The frozen thresholds were not changed. The correct decision is **not promoted**: the new-seed confirmation gate and targeted-rescue gate both remain false. The result is limited to a 129,600-parameter synthetic byte-level associative-retrieval task; it does not establish natural-language memory, planning, general reasoning, or AGI.

A subsequent workflow rerun was triggered by the PR #30 documentation update: [run 50440059364](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50440059364). It was pending at the time of this report and is not counted as evidence until its aggregate artifact is inspected.
