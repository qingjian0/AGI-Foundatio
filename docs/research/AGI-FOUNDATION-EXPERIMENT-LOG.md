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


## Staged retrieval curriculum, five-seed rerun, and Oracle validation (2026-12-10)

### Prompt-only symbolic oracle

- Corrected the Oracle workflow environment to install CPU PyTorch, because importing the package previously eagerly imported the model modules.
- The corrected Oracle matrix passed for seeds 17, 29, and 43. All three artifacts were downloaded and inspected.
- Each seed used 128 examples per task on train and OOD (640 examples per split across five task families). Every task scored 128/128 on each split; aggregate exact match was 100% train and 100% OOD for all three seeds.
- Corrected workflow: [48466395072](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466395072). Oracle artifacts: `symbolic-oracle-seed-17`, `symbolic-oracle-seed-29`, and `symbolic-oracle-seed-43`.
- This verifies the current synthetic benchmark contract and provides an algorithmic upper bound. It is not a learned-model result.

### Five-seed delayed-retrieval rerun

- Workflow: [48465994016](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48465994016), matched-seed job completed successfully.
- Downloaded and checked 10 per-seed JSON reports, 10 checkpoints, and the aggregate summary. Seeds: 17, 29, 43, 71, 101; candidates A/B; 100 steps; batch 4; learning rate 3e-4; eight train and eight OOD examples; eight-byte generation cap; CPU.
- Candidate A: train/OOD free-running exact match 0%; teacher-forced byte accuracy 14.64% / 9.29%; mean elapsed 15.35 seconds/seed.
- Candidate B: train/OOD free-running exact match 0%; teacher-forced byte accuracy 13.57% / 7.50%; mean elapsed 51.19 seconds/seed.
- Both candidates have 129,600 trainable parameters. B is about 3.34× slower in this run and has no exact-match advantage.

### Four-stage retrieval curriculum

- Workflow: [48465994016](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48465994016), staged-curriculum job completed successfully.
- Evaluated revision: `c9346d47fd7cb9499e89bb55a237c145c2298482`; import-order-only cleanup followed, and the corrected workflow environment is being rerun in [48466395072](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466395072).
- Downloaded and checked the complete artifact: 24 per-seed JSON reports, 24 model checkpoints, and one aggregate summary. Coverage was exactly 2 candidates × 4 stages × 3 seeds; every report had 129,600 trainable parameters, 8 train examples, 8 OOD examples, 250 steps, batch 2, learning rate 1e-3, and an eight-byte generation cap.
- Seeds: 17, 29, 43. Stage 0: one fact per prompt; stage 1: target plus two distractors; stage 2: target plus eight distractors with randomized target position; stage 3: nine facts shuffled.
- All 24 reports scored 0% free-running exact match on both train and OOD. Teacher-forced exact match was also 0% throughout.

| Stage | Candidate | Train teacher-forced byte accuracy | OOD teacher-forced byte accuracy | Mean elapsed seconds/seed |
|---|---|---:|---:|---:|
| One fact per prompt | A | 28.57% | 20.24% | 4.37 |
| One fact per prompt | B | 14.29% | 7.74% | 12.68 |
| Two distractors | A | 24.40% | 15.48% | 6.21 |
| Two distractors | B | 4.76% | 2.98% | 18.23 |
| Eight distractors, randomized target position | A | 13.69% | 11.31% | 11.83 |
| Eight distractors, randomized target position | B | 13.10% | 13.69% | 37.26 |
| Eight shuffled facts | A | 10.71% | 10.12% | 11.45 |
| Eight shuffled facts | B | 16.07% | 7.14% | 37.07 |

- “One fact per prompt” refers to one key/value fact in each prompt; the train split still contains eight independent examples. The result therefore shows failure to fit the tested eight-example set, not a one-example memorization test.
- Candidate B was approximately 2.9–3.2× slower than A across the four stage measurements. Neither candidate showed an exact-match benefit.
- Decision: do not scale either candidate on the basis of partial-byte accuracy. Next run parameter-matched GRU/MLP baselines and memory-specific ablations (no read, shuffled memory, and capacity sweep) with matched data, seeds, optimizer budget, and decode limits.

### Validation and remaining jobs

- Foundation validation, including Ruff, passed: [48466297292](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466297292).
- The corrected Oracle matrix passed in run 48466395072. At the time of this log update, its duplicate staged-curriculum and earlier memorization-curve jobs were still running; their results remain pending and will be checked separately.
- No real-corpus training, GPU throughput benchmark, or AGI capability result is claimed.

## Verified duplicate-run curriculum results (2026-12-10; Run 82)

- Workflow: [48466395072](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466395072), evaluated revision `480c8496228065c947374c42a1e84475c5dce59e`.
- All 12 jobs completed successfully. The staged curriculum artifact `staged-retrieval-curriculum` was downloaded and inspected: 24 per-seed JSON reports, 24 model checkpoints, and one aggregate summary.
- Protocol consistency checked across all 24 reports: candidates A/B; 129,600 trainable parameters each; seeds 17/29/43; four stages; 8 train and 8 disjoint-key OOD examples; 250 optimizer steps; batch size 2; learning rate 1e-3; maximum generation 8 bytes.
- Every report had 0/8 free-running exact matches on both train and OOD. Teacher-forced exact match was also 0 throughout. The symbolic oracle matrix passed separately on all three seeds and all five task families (100% train/OOD exact match, 128 examples/task/split).
- Aggregate byte-accuracy diagnostics (not capability success):

| Stage | Candidate | Train byte accuracy | OOD byte accuracy | Mean seconds/seed |
|---|---|---:|---:|---:|
| Single fact | A | 24.40% | 5.36% | 6.05 |
| Single fact | B | 13.10% | 7.74% | 16.41 |
| Two distractors | A | 23.81% | 16.07% | 8.38 |
| Two distractors | B | 13.69% | 7.14% | 23.82 |
| Eight distractors, randomized target | A | 14.29% | 6.55% | 15.67 |
| Eight distractors, randomized target | B | 8.33% | 5.95% | 48.99 |
| Eight shuffled facts | A | 15.48% | 7.74% | 15.93 |
| Eight shuffled facts | B | 16.07% | 7.14% | 48.87 |

- Interpretation: even the easiest eight-example training split was not exactly memorized. Loss reduction and partial-byte accuracy did not translate into complete retrieval. Candidate B was substantially slower and did not improve exact match.
- Decision: neither A nor B is promoted. Stop repeating variants of the same byte-retrieval recipe. The next cognitive-architecture gate is a parameter-matched GRU/MLP control and explicit memory ablations, with identical samples, seeds, optimizer budget, and decode protocol. Add a tiny deterministic copy/lookup task as a trainer-interface sanity check before the larger comparison.
- Foundation validation Run 608 passed: [48466399960](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466399960).
- This remains synthetic-task research. It does not count as real-corpus pretraining or as a trained 97.6M base model.


## Nested memorization curve verified in corrected Run #82 (2026-12-10)

- Workflow [48466395072](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466395072) completed with all 12 jobs successful. The `delayed-retrieval-memorization-curve` artifact (ID `16364870756`) was downloaded and inspected.
- Artifact contains 24 per-seed JSON reports, 24 checkpoints, and one summary. Coverage: candidates A/B × sample sizes 1/2/4/8 × seeds 17/29/43. Each candidate has 129,600 trainable parameters; OOD is fixed at 8 examples; 100 steps; batch 4; LR 3e-4; maximum generation 8 bytes.
- Every report had 0% free-running exact match and 0% teacher-forced exact match on both train and OOD.

| Candidate | Train examples | Train byte accuracy | OOD byte accuracy | Mean seconds/seed |
|---|---:|---:|---:|---:|
| A | 1 | 28.57% | 4.17% | 11.42 |
| A | 2 | 30.95% | 8.33% | 11.21 |
| A | 4 | 11.90% | 7.14% | 11.10 |
| A | 8 | 7.14% | 1.79% | 11.37 |
| B | 1 | 38.10% | 8.33% | 39.55 |
| B | 2 | 30.95% | 8.33% | 40.17 |
| B | 4 | 16.67% | 10.12% | 40.93 |
| B | 8 | 16.67% | 8.93% | 42.24 |

- The corrected curve confirms no exact memorization at any sample size. Candidate B averaged about 3.6× Candidate A's CPU time. Partial-byte accuracy does not establish retrieval.
- Corrected five-seed pilot artifact (ID `16363998036`) independently reproduced 0% exact match for both candidates. Mean CPU time was A 15.97s/seed and B 51.80s/seed; mean teacher-forced byte accuracy remained A 14.64%/9.29% and B 13.57%/7.50%.
- All 12 workflow jobs passed. Foundation validation [48466399960](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466399960) also passed.
- Decision: stop repeating the same byte-retrieval recipe. Next implement a tiny deterministic copy/lookup trainer sanity test, then parameter-matched GRU/MLP controls and B-specific memory read/shuffle/capacity ablations.


## Minimal single-symbol copy/lookup sanity experiment queued (2026-12-10)

- Added a separate synthetic task where each prompt contains one uppercase symbol and requests that exact symbol as the completion. Train and OOD use disjoint symbol alphabets with identical prompt syntax.
- Added a prompt-only symbolic oracle for the task; tests cover deterministic generation, train/OOD symbol disjointness, malformed prompts, and target/metadata poisoning.
- Added `scripts/run_copy_lookup_sanity.py`: Candidate A/B; seeds 17/29/43; eight train and eight OOD examples; 500 steps; batch 4; learning rate 1e-3; two-byte generation cap; CPU. Reports include Oracle validity, train/OOD exact match, teacher-forced byte metrics, elapsed time, and checkpoints.
- Added a dedicated CI job uploading six per-seed reports, six checkpoints, and one summary. A green workflow means execution completed; model success is determined from exact-match metrics, not job status.
- Acceptance: train exact match tests whether the candidate fits the simplest copy set; OOD exact match tests copying held-out symbols. Failure blocks the larger GRU/MLP and memory-ablation comparison until the trainer/task interface is diagnosed.
- Results are pending; this protocol has not yet run.


## Single-symbol copy/lookup V1 result (2026-12-10)

- Workflow [48471805909](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48471805909), copy/lookup job completed successfully. Downloaded and checked six per-seed reports, six checkpoints, and one summary (artifact 16366221812). The earlier run [48471238571](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48471238571) produced the same exact-match outcome.
- Protocol: A/B, 129,600 parameters each; seeds 17/29/43; eight train and eight OOD examples; 500 steps; batch 4; LR 1e-3; one-byte target; train/OOD symbol alphabets disjoint; CPU.
- Prompt-only Oracle solved all 48 examples (24 train + 24 OOD) exactly.
- Candidate A: 1/24 train exact match (4.17%); 0/24 OOD exact match; teacher-forced byte accuracy 4.17% train / 0% OOD.
- Candidate B: 0/24 train and 0/24 OOD exact match; teacher-forced byte accuracy 0% on both splits.
- Run #86 mean elapsed time: A 8.92 seconds/seed; B 25.44 seconds/seed (~2.85× slower). Run #85 produced the same exact-match scores with higher wall time, so elapsed values are runner measurements rather than model capability metrics.
- The 44-byte fixed-instruction prompt was not a sufficiently minimal copy probe. Loss decreased during training but did not produce reliable copying, especially on held-out symbols.
- Decision: retain V1 as a negative diagnostic; shorten the prompt to a two-byte sequence symbol-plus-separator for V2, keeping one-byte targets and disjoint OOD symbols. V2 will isolate one-step state retention from long fixed prompt processing.


## Minimal two-byte copy/lookup V2 queued (2026-12-10)

- V1 result: Candidate A achieved 1/24 train exact matches and 0/24 OOD; Candidate B achieved 0/24 on both splits. Oracle was 100% on all examples. The 44-byte fixed-instruction prompt did not isolate the minimal state-copy operation.
- V2 changes only the task interface: prompt is exactly two bytes (one uppercase symbol followed by a separator), target is the same one-byte symbol, and train/OOD symbol alphabets remain disjoint.
- Same controlled protocol: candidates A/B, seeds 17/29/43, eight examples per split, 500 steps, batch 4, LR 1e-3, two-byte generation cap, CPU.
- Reports include first and final loss, prompt byte count, exact-match metrics, teacher-forced byte accuracy, elapsed time, and checkpoints.
- Artifact name: `copy-lookup-sanity-v2`. Results are pending; V2 is intended to isolate one-step state retention from long fixed prompt processing.


## Copy/lookup V2 result and V3 protocol correction (2026-12-10)

- V2 workflow: [48473130197](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48473130197); artifact `copy-lookup-sanity-v2` (ID `16365414646`) contains six reports, six checkpoints, and a summary.
- Both candidates reached 24/24 train exact match across three seeds (100%); both scored 0/24 OOD. Teacher-forced byte accuracy was 100% train / 0% OOD. Mean final loss was 0.00083 for A and 0.00187 for B. Mean CPU time was 0.93s/seed for A and 1.56s/seed for B.
- V2 OOD used byte symbols never present in training. Because the byte embedding/output rows for those symbols were untrained, OOD=0 is confounded by unseen token IDs; it is not a clean test of the copy operation.
- V3 corrects the split: train and OOD share the same eight target symbols and both prefixes, but hold out prefix/symbol pairings. Training sees P+A..D and Q+E..H (with symbols deterministically shuffled by seed); OOD sees Q+A..D and P+E..H. Each prompt is three bytes (prefix, target symbol, separator), and the target is the middle symbol.
- V3 keeps candidates A/B, seeds 17/29/43, eight train and eight OOD examples, 500 steps, batch 4, LR 1e-3, and two-byte generation cap. Reports include first/final loss and exact/teacher-forced metrics. Results are pending.


## Copy/lookup V3 compositional generalization result (2026-12-10)

- Workflow: [48473705600](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48473705600), copy/lookup job completed successfully.
- Artifact: `copy-lookup-sanity-v3` (ID `16366603249`), six per-seed JSON reports, six checkpoints, one summary; all reports were downloaded and inspected.
- Task: three-byte prompt (prefix, target symbol, separator); one-byte target. Train and OOD share all eight target symbols (A-H) and both prefixes (P/Q), but OOD uses the complementary prefix/symbol pairings not seen in train. Oracle exact match is 100% on all train/OOD examples.
- Protocol: candidates A/B; seeds 17/29/43; 8 train + 8 OOD examples; 500 optimizer steps; batch 4; LR 1e-3; max-new-bytes 2; CPU; both candidates 129,600 trainable parameters.

| Candidate | Seed 17 OOD | Seed 29 OOD | Seed 43 OOD | Aggregate train exact | Aggregate OOD exact | Mean seconds/seed |
|---|---:|---:|---:|---:|---:|---:|
| A | 3/8 | 1/8 | 3/8 | 24/24 (100%) | 7/24 (29.17%) | 2.18 |
| B | 6/8 | 8/8 | 6/8 | 24/24 (100%) | 20/24 (83.33%) | 4.10 |

- Mean final loss: A 0.001267; B 0.002255. Train teacher-forced byte accuracy was 100% for both; OOD byte accuracy matched the exact-match results because each target is one byte.
- Candidate B outperformed A by 54.16 percentage points on this OOD split, at approximately 1.88× CPU time. This is the first positive measured evidence for the external-memory candidate on a compositional generalization task.
- Interpretation is deliberately narrow: three seeds, eight target symbols, one split design, synthetic prompts. Next test multiple pairings/permutations and more seeds, then compare with a parameter-matched GRU/MLP baseline and run memory ablations.
- Foundation validation passed: [48473851831](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48473851831).


## Copy/lookup V3 replication queued (2026-12-10)

- Initial V3 result passed the narrow fit gate: both candidates achieved 24/24 train exact match; Candidate B achieved 20/24 OOD versus Candidate A at 7/24 across seeds 17/29/43.
- Expanded the copy/lookup CI job to 12 seeds (11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61), retaining 8 train + 8 OOD examples, 500 optimizer steps, batch 4, LR 1e-3, and CPU execution. The task builder deterministically shuffles the shared eight symbols per seed and holds out complementary prefix/symbol pairings.
- Artifact: `copy-lookup-v3-twelve-seed-replication`; expected contents are 24 per-seed reports, 24 checkpoints, and one aggregate summary.
- Acceptance: verify all reports use the intended protocol and 129,600 trainable parameters; require 100% train exact match before interpreting OOD; publish per-seed scores and runtime. A failed train-fit gate invalidates the OOD comparison.
- This replication tests whether the initial B-over-A gap persists across more pairings and random initializations. It does not broaden the task beyond the same synthetic one-byte copy operation.
- Pending: workflow completion and artifact inspection. The three-seed V3 result remains preliminary until replication is complete.
- Follow-on after replication: parameter-matched GRU and MLP controls, then B memory ablations (no read, shuffled memory, and capacity sweep) under the same split/seed protocol.


## Copy/lookup V3 twelve-seed replication result (2026-12-10)

- Workflow: [48475089627](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48475089627); copy/lookup job completed successfully.
- Artifact: `copy-lookup-v3-twelve-seed-replication` (ID `16367982739`), 24 per-seed JSON reports, 24 checkpoints, one summary. All reports were downloaded and inspected.
- Protocol: candidates A/B; 12 seeds/permutations (11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61); 8 train + 8 OOD examples per split; shared target symbols A-H and prefixes P/Q; held-out prefix/symbol combinations; 500 steps; batch 4; LR 1e-3; max-new-bytes 2; 129,600 parameters per model.
- Oracle exact match: 100% for all 192 train/OOD examples.

| Candidate | Train exact | OOD exact | OOD per seed | Mean seconds/seed | Mean final loss |
|---|---:|---:|---|---:|---:|
| A | 96/96 (100%) | 37/96 (38.54%) | 1, 3, 7, 1, 4, 2, 3, 3, 3, 4, 5, 1 | 1.40 | 0.001139 |
| B | 96/96 (100%) | 83/96 (86.46%) | 8, 6, 8, 8, 5, 7, 6, 6, 7, 8, 7, 7 | 2.26 | 0.002213 |

- Candidate B beat A in all 12 paired seed splits. Mean paired OOD exact-match difference was 47.92 percentage points; paired t interval across seed-level differences was approximately 31.4–64.4 points (95%). B was about 1.61× slower on this CPU runner.
- This strengthens the evidence for Candidate B on the specific compositional copy benchmark, but does not establish broad reasoning, memory consolidation, or AGI. Next compare with parameter-matched GRU/MLP controls and expand task families.
- At the time of inspection, the full workflow still had other diagnostic jobs running; the copy/lookup job and its artifact were complete.


## Parameter-matched GRU/MLP controls queued (2026-12-10)

- Added a sparse GRU control with 127 hidden units and 448 fixed-zero recurrent weights. Its trainable count is exactly 129,600.
- Added a causal three-byte-window MLP with 64-dimensional tied byte embeddings, 440 hidden units, and a learned position bias. Its trainable count is exactly 129,600.
- Added stateful incremental-forward tests, parameter-budget tests, and gradient-finiteness tests for both controls.
- Added `scripts/run_copy_lookup_controls.py` to compare A/B/GRU/MLP on the vocabulary-matched compositional copy task. Protocol: five initialization seeds (17/29/43/71/101) × three data permutations (101/202/303), eight train and eight OOD examples, 500 steps, batch 4, LR 1e-3, two-byte decode cap, CPU. This yields 60 per-seed/permutation reports and checkpoints.
- All four models are asserted to have exactly 129,600 trainable parameters and use identical data/optimizer/decode settings within each seed/permutation cell. GRU is explicitly sparse with 448 fixed-zero recurrent weights; MLP uses a fixed three-byte causal context.
- Results are pending; no control-model superiority is claimed before artifacts are inspected.


## Isolated GRU/MLP control workflow (2026-12-10)

- The first four-way control workflow run (48475868401) was cancelled by the broad cognitive workflow concurrency group before the control job began; no control-model results were produced.
- Moved the 4-way A/B/GRU/MLP comparison into a dedicated workflow with its own non-cancelling concurrency group. This prevents unrelated cognitive diagnostic updates from cancelling the 60-cell comparison.
- Protocol remains five initialization seeds (17/29/43/71/101) × three data permutations (101/202/303), four models, 8 train + 8 OOD examples, 500 steps, batch 4, LR 1e-3, CPU, and exact 129,600 trainable parameters.
- The broad cognitive workflow no longer schedules the same controls job, avoiding duplicate execution. Dedicated workflow results are pending.


## Parameter-matched A/B/GRU/MLP control results (2026-12-10)

- Dedicated push workflow [48479131168](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48479131168) and PR workflow [48479136196](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48479136196) both completed successfully on the same commit.
- Artifacts: push ID 16369825575 and PR ID 16370025787. Each contains 60 per-cell JSON reports, 60 checkpoints, and one summary. Both artifacts reproduce identical aggregate metrics.
- Protocol: A/B/GRU/MLP; five initialization seeds (17/29/43/71/101) × three data permutations (101/202/303); eight train and eight OOD examples per cell; 500 steps; batch 4; LR 1e-3; max-new-bytes 2; CPU. All 60 reports have exactly 129,600 trainable parameters, 100% prompt-only Oracle exact match on train/OOD, and identical optimizer settings.

| Model | Train exact | OOD exact | OOD by permutation 101 / 202 / 303 | Mean seconds/cell | Mean final loss |
|---|---:|---:|---:|---:|---:|
| A | 120/120 (100%) | 59/120 (49.17%) | 18/40 / 21/40 / 20/40 | 1.74 | 0.001229 |
| B | 120/120 (100%) | 106/120 (88.33%) | 37/40 / 35/40 / 34/40 | 2.84 | 0.002278 |
| Sparse GRU | 43/120 (35.83%) | 0/120 (0%) | 0/40 / 0/40 / 0/40 | 2.84 | 0.699440 |
| Causal MLP | 120/120 (100%) | 63/120 (52.50%) | 20/40 / 21/40 / 22/40 | 2.76 | 0.00000214 |

- Across 15 matched B-vs-A seed/permutation cells, mean OOD difference was +39.17 percentage points (12 wins, 2 ties, 1 loss). B-vs-MLP difference was +35.83 points (13 wins, 2 ties, 0 losses). MLP-vs-A difference was +3.33 points (5 wins, 2 ties, 8 losses).
- B averaged 2.84 seconds/cell versus A at 1.74 seconds/cell (~1.64×).
- Fit-gate interpretation: A, B, and MLP reached 100% train exact match in all 15 cells. GRU reached only 35.83% aggregate train exact match and 0/15 cells at 100% train fit. Its 0% OOD score is therefore a failed-fit result, not evidence of zero generalization after learning; the GRU needs tuning or redesign under a matched search/compute budget.
- This supports a robust B advantage over A and the current causal MLP on this narrow three-byte, one-byte-target synthetic held-out-pairing task. It does not establish delayed long-context retrieval, broad reasoning, language competence, or AGI. Next isolate B with no-read, shuffled-memory, and capacity ablations, and improve the GRU fit gate.



## Candidate B memory ablation results (2026-12-10)

- Isolated push workflow [48487857684](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48487857684), artifact 16374585231, and PR workflow [48487864474](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48487864474), artifact 16373611173, both passed.
- Both artifacts contain 105 JSON reports and 105 checkpoints and reproduce identical aggregate metrics across all 7 variants × 5 initialization seeds × 3 data permutations.
- All 105 cells use exactly 129,600 trainable parameters, 500 steps, batch 4, LR 1e-3, 8 train + 8 OOD examples, and pass 100% train exact-match fit gate.
 
| Variant | OOD exact | Per permutation 101 / 202 / 303 | Mean seconds/cell |
|---|---:|---:|---:|
| Learned read, capacity 256 | 106/120 (88.33%) | 92.5% / 87.5% / 85.0% | 1.737 |
| Read disabled, capacity 256 | 71/120 (59.17%) | 65.0% / 47.5% / 65.0% | 0.909 |
| Shuffled value bank, capacity 256 | 107/120 (89.17%) | 92.5% / 87.5% / 87.5% | 1.826 |
| Learned read, capacity 1 | 109/120 (90.83%) | 92.5% / 87.5% / 92.5% | 1.702 |
| Learned read, capacity 2 | 106/120 (88.33%) | 92.5% / 85.0% / 87.5% | 1.819 |
| Learned read, capacity 3 | 106/120 (88.33%) | 92.5% / 87.5% / 85.0% | 1.753 |
| Learned read, capacity 8 | 106/120 (88.33%) | 92.5% / 87.5% / 85.0% | 1.792 |

- Paired over 15 seed/permutation cells: no-read lost to learned-cap256 in 14 cells and won 1, with mean difference -29.17 pp. Shuffled-values tied in 14 and won 1, with mean difference +0.83 pp. Capacity 1 tied in 13 and won 2, with mean difference +2.50 pp; capacities 2/3/8 were effectively unchanged.
- Interpretation: reading prior hidden states materially helps this particular tiny copy/lookup task relative to no-read, but the shuffled-value intervention does not reduce performance. Thus the current experiment does **not** establish precise key/value content addressing. Capacity 1 is sufficient for this 3-byte prompt and does not test long-context memory scaling. The current benchmark is too short and structurally simple to validate an associative memory mechanism.
- Next benchmark must use multiple key/value facts, a query whose answer is not itself present as the last symbol, and controlled context-length extrapolation (train short contexts, evaluate longer contexts); include no-read, shuffled-slot, zero-memory, and capacity variants with train-fit gates.
- Foundation CI on this commit failed only at Ruff import sorting in `scripts/run_memory_ablations.py`; import order was fixed in commit `93ec6ca55fa526e69ae28eda2a5c334c55442bcd`. A new CI run is triggered by that fix.


## Associative retrieval v2 protocol correction (2026-12-10)

- V1 used three-byte values (`V00`–`V31`), 96 training examples, and 400 optimizer steps. All 30 cells failed the strict 100% train exact-match gate; v1 OOD scores are not architecture comparisons.
- V2 uses 32 distinct printable ASCII answer symbols, making every target exactly one UTF-8 byte. Training is reduced to 24 examples (8 each at 2/4/8 facts), and the optimizer budget increases to 1,200 steps.
- The 16/24-fact evaluation sets remain held out; five variants, three initialization seeds, two data permutations, batch size 4, learning rate 1e-3, and exact 129,600-parameter budgets remain unchanged.
- Reports include exact-match and teacher-forced metrics grouped by queried fact position (early/middle/late) for training and each OOD context length. The 100% train exact-match gate remains unchanged.
- Oracle/tests enforce one-byte targets, query-position metadata, all three position buckets, and exact parameter matching.
- Protocol implementation is committed separately from results. No V2 model outcome is claimed until all workflow artifacts are inspected.


## Associative retrieval V2 measured result (2026-12-10)

- Workflow: [48542329889](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48542329889); artifact ID `16406752663` contains 30 JSON reports, 30 checkpoints, and `summary.json`. The workflow completed successfully, and all reports/checkpoints were downloaded and inspected.
- Protocol: five variants (recurrent A; memory B capacities 64 and 256; B read-disabled; B shuffled-values), three initialization seeds (17/29/43), two data permutations (101/202), 24 train examples, 32 evaluation examples at each of 16/24 facts, 1,200 steps, batch 4, LR 1e-3. Every cell has exactly 129,600 trainable parameters and one-byte targets.
- **All 30 cells failed the 100% training exact-match gate.** Therefore OOD values are diagnostic only and must not be used to rank architectures.

| Variant | Train exact | 16-fact OOD exact | 24-fact OOD exact | Mean CPU seconds/cell |
|---|---:|---:|---:|---:|
| Recurrent A | 16/144 (11.11%) | 5/192 (2.60%) | 4/192 (2.08%) | 38.62 |
| Memory B cap64 | 23/144 (15.97%) | 4/192 (2.08%) | 2/192 (1.04%) | 111.43 |
| Memory B cap256 | 16/144 (11.11%) | 8/192 (4.17%) | 8/192 (4.17%) | 110.47 |
| B no-read | 18/144 (12.50%) | 5/192 (2.60%) | 4/192 (2.08%) | 39.24 |
| B shuffled-values | 19/144 (13.19%) | 6/192 (3.13%) | 4/192 (2.08%) | 117.23 |

- Because targets are one byte, teacher-forced byte accuracy equals exact-match in this protocol; it provides no separate multi-token generation signal.
- Mean loss decreased in every variant, but this did not produce reliable exact retrieval. Candidate B capacity 256 has the highest OOD point estimates, but its training fit gate also failed; no architecture is selected.
- Next diagnostic: isolate single-example memorization on the simplest two-fact prompt before changing architecture size or starting larger pretraining. Workflow [48551252723](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48551252723) runs recurrent A and memory B cap256 across 3 seeds × 2 permutations, 1 training example, and 1,200 steps. Its artifact and scores are pending.

## Single-example associative retrieval overfit diagnostic (Run 48551252723)

- Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48551252723
- Artifact: `associative-retrieval-single-example-overfit`, ID `16410046275`; 12 JSON reports and 12 checkpoints. Artifact SHA-256: `2f6af6cb8846e02cf10eac81473f5507e654a59d74067f7afd7497daa252d57f`.
- Protocol: recurrent A and memory B capacity 256; seeds 17/29/43 × permutations 101/202; exactly one two-fact training example per cell; 1,200 optimizer steps; batch 4; LR 1e-3; 129,600 trainable parameters; OOD evaluation on 32 examples each at 16 and 24 facts. All 12 reports were downloaded and inspected.

| Candidate | Train fit | OOD 16 facts | OOD 24 facts | Mean CPU seconds/cell |
|---|---:|---:|---:|---:|
| Recurrent A | 6/6 (100%) | 0/192 (0%) | 1/192 (0.52%) | 39.70 |
| Memory B cap256 | 6/6 (100%) | 3/192 (1.56%) | 0/192 (0%) | 108.71 |

- Both candidates can memorize the single fixed two-fact example, with final training loss near zero. Neither transfers that mapping rule to newly generated long-context maps; combined OOD exact match is 4/384 (1.04%).
- Candidate B's small OOD point estimate is not a meaningful advantage at this sample size and collapses to zero at 24 facts. B is about 2.74× slower than A in this CPU run.
- Interpretation: the basic optimization path can fit one example; the unresolved problem is learning a reusable key/value retrieval operation across independently generated maps and extrapolating to longer contexts. This does not establish that the architecture is incapable.
- Next protocol correction: generate multiple queries from each shared training map so the same key/value associations are observed under different query positions; balance key/value symbol coverage; first require 100% train exact match, then evaluate unseen maps and longer contexts. Retain prompt-only Oracle, no-read, shuffled-value, and capacity controls. Do not rank models when the train-fit gate fails.

## Shared-map multi-query associative retrieval v3 protocol (2026-12-10)

- Motivation: v2 generated one independently randomized map per query. That makes each query a new mapping and does not give the learner repeated queries over the same underlying associations.
- v3 changes the sampling unit to a map. Every training map produces one query for every key, with fact order shuffled independently for each query. The workflow training set uses four 2-fact maps, two 4-fact maps, and one 8-fact map (24 query examples).
- OOD evaluation uses entirely separate map IDs and queries every key in each map at 16 and 24 facts. Evaluation counts are rounded up to complete maps, so actual sample counts can exceed the requested minimum of 32.
- The symbolic Oracle continues to parse prompt text only. Tests verify complete per-map key coverage, identical underlying facts across queries, disjoint train/OOD map IDs, full OOD map query coverage, one-byte targets, and exact 129,600-parameter matching.
- Existing five model variants, three seeds, two permutation seeds, 1,200 steps, batch size 4, and learning rate 1e-3 are retained for comparability. All architecture rankings remain gated on 100% training exact match.
- This is a protocol correction, not a measured result. No model outcome is claimed until the v3 workflow completes and its reports/checkpoints are inspected.

## Shared-map v3 sample-count clarification

- `train_count` and `eval_count` now mean minimum query examples **per fact-count length**, not total examples. The generator rounds each length up to complete maps, with one query per key.
- The v3 context-extrapolation workflow uses `--train-count 8`, yielding 24 training queries: 4 maps × 2 facts, 2 maps × 4 facts, and 1 map × 8 facts.
- Scaling workflow levels 2/4/8/16 therefore yield 14/28/56/112 training queries respectively, rather than silently collapsing the lower levels to the same dataset size.


## Shared-map associative retrieval v4 (2026-12-11)

- v4 keeps the v3 training distribution and parameter-matched candidate set, but increases OOD replication to 64 independently generated maps per fact length (16 and 24 facts).
- Each OOD map contributes one sampled key query. This keeps all 64 maps as independent evaluation units while keeping the 30-cell CPU budget bounded; position buckets are summarized across maps. Queries within a map remain a statistical cluster; the map, not the query, is the bootstrap sampling unit.
- Each map receives a SHA-256 digest over its canonical sorted key/value bindings. The generator rejects any train/OOD digest overlap and reports the number of unique map hashes.
- Per-map exact-match and byte-accuracy metrics are stored in each cell report. The 95% percentile interval is calculated from 2,000 map-level bootstrap replicates. Query-weighted accuracy and early/middle/late query-position metrics are also retained as descriptive diagnostics.
- Five variants, three initialization seeds, two permutation seeds, 1,200 optimizer steps, batch size four, and learning rate 1e-3 remain the default comparison budget (30 cells).
- The v4 workflow is separate from the in-flight v3 run. No model is ranked unless its training exact match is 100%; map-level uncertainty and independent-map coverage must accompany any OOD claim.
- The 64-map design improves on v3's two OOD maps per length and permutation, but intervals remain conditional on the deterministic seed family and should be complemented by additional independent permutation seeds before a final architecture decision.


## Shared-map v3 completed results (Run 48623062422)

- The workflow completed successfully. Artifact 16450743040 contains 30 per-cell JSON reports, 30 checkpoints, and summary.json; the downloaded ZIP SHA-256 is 3ca1b44753f2987b51382378b929b4eba359b0459c6381f21ce0a15670f1099a.
- All 30 JSON reports and 30 checkpoints were present. All checkpoints load as PyTorch state dictionaries with the expected variant/seed/permutation metadata and 129,600 trainable parameters.
- None of the 30 cells passed the 100% training exact-match gate. Therefore no architecture ranking or winner is declared.
- Aggregate results across six cells per variant:

| Variant | Train exact | OOD 16 facts | OOD 24 facts | Mean CPU seconds/cell |
|---|---:|---:|---:|---:|
| Recurrent A | 10/144 (6.94%) | 6/192 (3.13%) | 9/288 (3.13%) | 52.0 |
| Memory B cap64 | 17/144 (11.81%) | 1/192 (0.52%) | 1/288 (0.35%) | 153.8 |
| Memory B cap256 | 13/144 (9.03%) | 6/192 (3.13%) | 11/288 (3.82%) | 152.1 |
| Memory B no-read | 17/144 (11.81%) | 5/192 (2.60%) | 10/288 (3.47%) | 52.3 |
| Memory B shuffled | 13/144 (9.03%) | 6/192 (3.13%) | 11/288 (3.82%) | 160.0 |

- The target alphabet contains 32 symbols, giving a uniform random-guess reference of 3.125%. OOD exact match is near this reference for all variants. Training accuracy is above that reference but far below the required fit gate.
- Each permutation/fact-length combination contains only two independent OOD maps. The query totals above are descriptive counts, not independent-map sample sizes. In particular, v3 cannot support narrow confidence intervals or a robust cross-map ranking.
- Memory B shuffled and cap256 have identical aggregate exact-match counts in this run. This does not establish that the memory reader learned key/value binding. No-read also remains close to the learned-memory variants.
- Decision: reject v3 for architecture selection; retain its data as a negative optimization/generalization result. Continue with v4's expanded independent-map sampling and map-level bootstrap, and add binding/update/interference interventions before claiming content-addressed associative retrieval.
