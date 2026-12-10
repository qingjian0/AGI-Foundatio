# AGI Foundation experiment log

## Run: synthetic cognitive diagnostics, 2026-12-09

- Workflow: [48388376805](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48388376805)
- Evaluated revision: `d3e87f5ea80f9a35ff74bdb171bdf2872e35d9b6`
- Candidates: A and B, each exactly 129,600 trainable parameters.
- Hardware: GitHub-hosted CPU runner.
- Scope: synthetic task diagnostics only; not a real-corpus or AGI capability evaluation.

### Results

| Probe | Candidate A | Candidate B | Interpretation |
|---|---:|---:|---|
| One-byte optimization sanity, 300 steps | loss 5.5503 → 0.0236; exact match | loss 5.5275 → 0.0316; exact match | Both models can optimize a fixed one-byte mapping. |
| Delayed retrieval, 8 train examples, 8 OOD, 200 steps, seed 17 | train EM 0/8; OOD EM 0/8 | train EM 0/8; OOD EM 0/8 | Neither candidate demonstrated exact retrieval in this short pilot. |
| Single-example delayed retrieval, 500 steps | train EM 0/1; OOD EM 0/1 | train EM 0/1; OOD EM 0/1 | Neither candidate passed this overfit diagnostic. |

Delayed-retrieval training loss moved from 5.6129 to 2.1417 nats/target byte for A and from 5.5759 to 2.1104 for B. Despite this loss reduction, exact-match remained zero on both train and OOD examples. Runtime for this 200-step probe was 31.56 seconds for A and 77.42 seconds for B on the hosted CPU runner.

For the single-example 500-step probe, A's final logged loss was 6.8750 and B's was 1.9076; neither produced an exact match. A's loss was highly unstable late in the run. These one-seed tiny-sample outcomes are diagnostic observations, not stable estimates.

### Decision

- Do not select A or B as the preferred cognitive architecture from these results.
- The one-byte test confirms the forward/backward/optimizer/generation path can fit a trivial mapping.
- The delayed-retrieval result is a failed capability probe for both candidates. Loss reduction alone is not sufficient evidence of retrieval.
- Candidate B took about 2.45× the elapsed time of A for the 200-step delayed-retrieval probe on this CPU run; this is a single-run measurement, not a hardware-general throughput claim.
- Keep both candidates experimental. No claim of general reasoning, long-term memory, planning, or AGI is supported.

### Next experiments

1. Inspect target-byte accuracy and per-position loss alongside exact-match to identify where retrieval generation fails.
2. Add a controlled memorization curve (1, 2, 4, 8 examples) with fixed prompts, values, and seeds; record train and OOD separately.
3. Tune optimization only after fixing the measurement protocol; compare learning-rate schedules and sequence lengths on identical data.
4. Add parameter-matched GRU/MLP and symbolic-oracle baselines, plus Candidate B memory ablations.
5. Run the existing five-seed A/B suite and publish per-seed reports before any architecture decision.



## Retrieval protocol correction and rerun

The initial delayed-retrieval prompt is 189 UTF-8 bytes, while Candidate B's default FIFO episodic memory retained only 128 hidden states. That meant the first 61 prompt bytes were discarded before answer generation; because the key/value fact is shuffled among distractors, some examples could lose the fact itself. The earlier A/B retrieval comparison therefore confounded retrieval ability with an undersized memory window.

Correction committed before the next five-seed comparison:
- Increase Candidate B's non-parametric FIFO capacity from 128 to 256 states. Trainable parameter count remains 129,600.
- Add a regression test asserting all generated retrieval prompts fit within the default memory window.
- Add teacher-forced target-byte accuracy and per-position accuracy alongside free-running exact match, separating representation/next-byte prediction from autoregressive error accumulation.
- Scope the five-seed workflow to delayed retrieval with 8 examples per split, batch size 4, 100 optimizer steps, and an 8-byte generation cap. This keeps the pilot focused and bounded on CPU; the broader five-task suite remains a separate later experiment.

The earlier five-seed all-task run did not complete and produced no aggregate report; it is not counted as evidence. The corrected rerun must publish all ten per-seed reports and the aggregate before comparing A and B. The old 0/8 result remains valid only for the original 128-state memory configuration and is not directly comparable to the corrected protocol.


## Completed five-seed all-task pilot (original 128-state configuration)

- Workflow: [48389334829](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48389334829)
- Evaluated revision: `42ff6c4de56b8b963ac2ba3f6b20bc87326a1829`
- Seeds: 17, 29, 43, 71, 101; 100 optimizer steps; batch size 8; 128 examples per task; five task families; CPU runner.
- Each candidate trained on 640 examples and evaluated on 640 OOD examples per seed.
- Both candidates had exactly 129,600 trainable parameters.

| Candidate | Train exact match | OOD exact match | Mean elapsed per seed |
|---|---:|---:|---:|
| A | 0/5 seeds; 0% on every task | 0/5 seeds; 0% on every task | 19.17 s |
| B | 0/5 seeds; 0% on every task | 0/5 seeds; 0% on every task | 60.50 s |

All five task families (delayed retrieval, compositional rules, causal intervention, grid planning, selective unknown) scored 0% exact match on both train and OOD for both candidates. The matched run therefore provides no evidence that either candidate learned the benchmark tasks at this training budget. Candidate B's measured training-plus-evaluation wall time was about 3.16x Candidate A's on this CPU runner; this is a single workflow environment comparison, not a general hardware claim.

This is a stronger negative result than the earlier seed-17 diagnostic: the failure is reproducible across five seeds and affects all five synthetic task families. It does not establish that either architecture is fundamentally incapable; it establishes that this model/training recipe did not learn these tasks under the tested budget.

The run used Candidate B's 128-state FIFO memory while delayed-retrieval prompts are 189 bytes. This truncates the oldest 61 states and creates a known retrieval-window confound for Candidate B. The corrected 256-state, task-scoped pilot described below supersedes the old retrieval comparison. The old all-task scores remain the recorded baseline for the original configuration.

## Corrected five-seed delayed-retrieval pilot (256-state memory)

- Workflow: [48390952505](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48390952505)
- Evaluated revision: `ead0b4ea1c062dfb0ffbd0104b203a95833aa2bd`.
- All seven workflow jobs completed successfully. Downloaded and inspected all five artifacts, including the ten candidate/seed JSON reports and aggregate summary.
- Protocol: synthetic delayed retrieval only; seeds 17, 29, 43, 71, 101; 100 optimizer steps; batch size 4; 8 train and 8 OOD examples per seed; learning rate 3e-4; maximum generation 8 bytes; CPU runner.
- Both candidates have 129,600 trainable parameters. Candidate B's non-parametric FIFO capacity is 256 states, sufficient for the 189-byte prompt under the current byte-level input path.

| Candidate | Train free-running EM | OOD free-running EM | Teacher-forced train byte accuracy | Teacher-forced OOD byte accuracy | Mean elapsed/seed |
|---|---:|---:|---:|---:|---:|
| A | 0/40 (0%) | 0/40 (0%) | 14.64% | 9.29% | 16.34 s |
| B | 0/40 (0%) | 0/40 (0%) | 13.57% | 7.50% | 51.23 s |

- No seed achieved a train or OOD exact match for either candidate.
- Teacher-forced accuracy is non-zero, but the full answer is not generated correctly. The teacher-forced signal is also weak and does not establish that the key/value retrieval operation was learned.
- Candidate B did not outperform A on this corrected pilot and required about 3.13x the mean CPU wall time per seed. This ratio is specific to this workflow runner and configuration.
- Decision: do not select either architecture. The 256-state fix removes the known memory-window truncation confound, but does not rescue retrieval performance. The earlier 128-state all-task results remain a separate historical baseline and are not pooled with this run.

### Diagnostic interpretation and next gates

1. Treat this as a negative result for the tested 100-step/8-example recipe, not as a proof of architectural impossibility.
2. Before increasing model size or starting a larger pretraining run, validate the benchmark with a deterministic symbolic oracle that must achieve 100% on train and OOD. A failed oracle means the task generator/evaluator contract is defective.
3. Add a controlled memorization curve at 1/2/4/8 examples with fixed examples, fixed prompt/value mapping, matched seeds, and enough optimization steps to distinguish failure to memorize from failure to generalize.
4. Add parameter-matched GRU/MLP baselines and Candidate B memory ablations only after the oracle and memorization controls pass.
5. Keep free-running exact match as the primary capability metric; report teacher-forced byte accuracy and per-position accuracy as diagnostics, never as substitutes for successful retrieval.


## Nested memorization curve protocol (queued)

- Added independent train/OOD per-task sample limits to the task trainer. The train set is a deterministic prefix of the same eight-example pool at sizes 1/2/4/8; the OOD set is held fixed at eight examples per task for every size.
- Added a multi-seed curve runner for Candidates A/B, seeds 17/29/43, 100 optimizer steps, batch size 4, and an eight-byte generation cap. It records free-running exact match, teacher-forced diagnostics, per-seed reports, checkpoints, and aggregate seed intervals at each sample size.
- The new GitHub Actions job is a controlled memorization diagnostic, not an architecture comparison against GRU/MLP and not an OOD-generalization claim. Results are pending until the artifact is downloaded and inspected.


### Memorization-curve runner bootstrap correction

The first workflow attempt exposed a script-import assumption: GitHub Actions executes the runner with the `scripts/` directory as `sys.path[0]`, so importing it as a `scripts` package failed. The runner now imports the sibling module directly. The corrected runner is being revalidated; no curve metrics are claimed from the failed bootstrap attempt.


## Completed nested memorization curve (2026-12-10)

- Workflow: [48463041741](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48463041741)
- Evaluated revision: `8749539c53fc40f0320ce964f71835d119a49dfb`.
- All 8 workflow jobs completed successfully. Downloaded and inspected the complete artifact: 24 per-seed JSON reports (2 candidates × 4 sample sizes × 3 seeds), 24 checkpoints, and one aggregate summary.
- Protocol: synthetic delayed retrieval; candidates A/B; seeds 17, 29, 43; nested train examples per task 1/2/4/8; fixed 8 OOD examples per seed; 100 optimizer steps; batch size 4; learning rate 3e-4; maximum generation 8 bytes; CPU runner. Both candidates have exactly 129,600 trainable parameters.
- All 24 reports were checked for candidate, seed, sample count, task, parameter count, OOD count, and metric presence. Every report used the intended delayed-retrieval task, 8 OOD examples, and the same 129,600-parameter budget.

| Candidate | Train examples/task | Teacher-forced train byte accuracy | Teacher-forced OOD byte accuracy | Train/OOD free-running exact match | Mean elapsed/seed |
|---|---:|---:|---:|---:|---:|
| A | 1 | 33.33% | 11.31% | 0% / 0% | 10.49 s |
| A | 2 | 35.71% | 8.33% | 0% / 0% | 10.19 s |
| A | 4 | 16.67% | 7.74% | 0% / 0% | 10.41 s |
| A | 8 | 7.74% | 2.38% | 0% / 0% | 10.27 s |
| B | 1 | 38.10% | 8.33% | 0% / 0% | 33.30 s |
| B | 2 | 30.95% | 8.33% | 0% / 0% | 34.33 s |
| B | 4 | 16.67% | 10.12% | 0% / 0% | 33.71 s |
| B | 8 | 11.90% | 4.17% | 0% / 0% | 33.00 s |

### Interpretation and decision

- Every candidate/sample-size/seed combination had zero free-running exact matches on both train and OOD.
- Increasing the nested training set from 1 to 8 examples did not produce a memorization curve. Teacher-forced byte accuracy generally deteriorated as sample count increased; partial-byte accuracy is not retrieval success.
- Candidate B did not establish a measurable advantage over A. Across the four sample sizes, its mean CPU elapsed time was about 33.59 s/seed versus 10.34 s/seed for A (about 3.25× in this workflow environment).
- With only three seeds and a synthetic task, these are diagnostic estimates, not broad generalization claims. The result rejects the tested 100-step recipe as a useful retrieval baseline; it does not prove either architecture fundamentally incapable.
- Decision: do not scale these candidates or increase the corpus/pretraining budget on the strength of these results. Next isolate the task interface with a staged retrieval curriculum (single fact → distractors → shuffled facts → longer contexts), and require exact memorization of the smallest task before introducing OOD. Keep exact match primary; retain teacher-forced metrics as diagnostics.
- The symbolic oracle remains a separate task-validity check; this curve does not substitute for oracle validation or a parameter-matched GRU/MLP comparison.

Foundation validation passed on the same workflow cycle: [48463048252](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48463048252). No real-corpus training, GPU benchmark, or AGI capability claim is made.


## Staged retrieval curriculum added (2026-12-10; validation queued)

- Added `src/agi_ai/retrieval_curriculum.py` with four controlled difficulty levels: (0) one key/value fact, (1) two distractors, (2) eight distractors with randomized target position, and (3) eight fully shuffled facts.
- Added `scripts/run_retrieval_curriculum.py` to train both parameter-matched candidates on eight fixed train examples and evaluate eight disjoint-key OOD examples per seed. Protocol: seeds 17/29/43, 250 optimizer steps, batch 2, learning rate 1e-3, 8-byte generation cap, CPU.
- Added tests requiring the prompt-only symbolic oracle to solve every generated train/OOD example at all four stages, plus deterministic generation and invalid-input checks.
- Added a dedicated three-seed symbolic-oracle workflow gate (128 examples/task on each split) and a staged-curriculum workflow job. Reports and checkpoints are uploaded as artifacts.
- Push workflow: [48465994016](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48465994016). Foundation validation: [48465996599](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48465996599). Both were queued at the time this entry was written; no staged-model results are claimed yet.
