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


## 100-candidate architecture search protocol (2026-12-10)

- Added `docs/research/100-CANDIDATE-ARCHITECTURE-SEARCH.md` and deterministic generator `scripts/generate_architecture_candidates.py`.
- The catalog allocates 100 unique blueprints across ten architecture families: 15 Transformer, 12 recurrent, 12 episodic-memory, 10 hierarchical-memory, 10 retrieval-augmented, 10 state-space, 10 iterative-reasoning, 8 dynamic-compute, 7 MoE, and 6 hybrid.
- Candidate lifecycle is explicitly `blueprint_only`; the generator does not instantiate 100 neural networks, certify parameter matching, or claim measured performance. Every blueprint requires implementation and parameter audit.
- Added tests for exact count, unique IDs and factor configurations, family allocation, deterministic generation, and invalid retrieval configurations.
- Screening prioritizes end-to-end copy/lookup overfit and trainer/decoder validation, then parameter-matched MLP/GRU controls and B-memory ablations, before broad architecture expansion.
- No model capability result is claimed by this search-space change.


## Copy/lookup micro-probe harness added (2026-12-10; execution pending)

- Added `build_copy_suite()` with short payloads (1–3 bytes), deterministic seed control, and disjoint train/OOD alphabets. This makes OOD transfer explicitly test unseen byte symbols rather than reusing training payloads.
- Added `scripts/run_copy_lookup_probe.py` for candidates A/B. It records initial/final train loss, train and OOD free-running exact match, teacher-forced diagnostics, parameter count, elapsed time, and checkpoints.
- Added tests for deterministic generation, split separation, and invalid sample counts.
- Added CI smoke execution for both candidates (one optimizer step, two examples). This checks the executable path only; it is not evidence of learned copying.
- The substantive probe protocol is 200 steps and at least 3 seeds per candidate. Results remain pending until the reports are executed and inspected.


## Copy/lookup experiment protocol correction and multi-seed run (2026-12-10)

- The initial draft used disjoint train/OOD alphabets, which would make OOD prediction depend on output symbols never trained. That split is unsuitable for measuring sequence-copy generalization.
- Corrected the generator to use a shared eight-byte alphabet and disjoint 2–3 byte payload sequences. The OOD set now tests recombination of known symbols into held-out sequences rather than unseen-token prediction.
- The generator rejects sample counts above the finite candidate-payload budget and verifies deterministic, non-overlapping splits.
- Added a six-job CPU matrix: candidates A/B × seeds 17/29/43, four training examples per split, 200 optimizer steps, learning rate 1e-3. Each job uploads its report and checkpoint.
- This is an end-to-end memorization/generalization diagnostic, not a broad architecture comparison. Results are pending until all six artifacts are inspected.


## Four-example copy/lookup probe completed (2026-12-10)

- Workflow: [48477057783](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48477057783).
- Evaluated revision: `0fa2f73c39f956a3d86712d7875fb8e34dd90caa`.
- All seven jobs passed: foundation validation plus six independent copy-probe runs. All six JSON reports and checkpoints were downloaded and inspected.
- Protocol: candidates A/B, seeds 17/29/43, exactly 129,600 trainable parameters each, four train examples and four OOD examples per run, 200 optimizer steps, batch size 4, AdamW learning rate 1e-3, CPU. Train/OOD payloads use the same eight-byte alphabet but have disjoint 2–3 byte sequences.
- Results:

| Candidate | Seed | Initial loss | Final loss | Train EM | OOD EM | Train byte accuracy | OOD byte accuracy | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 17 | 5.4854 | 1.6984 | 0/4 | 0/4 | 0.00% | 0.00% | 2.31 |
| A | 29 | 5.6047 | 1.9699 | 0/4 | 0/4 | 0.00% | 0.00% | 3.45 |
| A | 43 | 5.5231 | 1.9247 | 0/4 | 0/4 | 0.00% | 0.00% | 3.48 |
| B | 17 | 5.4944 | 1.7057 | 0/4 | 0/4 | 33.33% | 18.18% | 10.60 |
| B | 29 | 5.4405 | 1.9669 | 0/4 | 0/4 | 0.00% | 0.00% | 6.66 |
| B | 43 | 5.4125 | 1.9273 | 0/4 | 0/4 | 33.33% | 0.00% | 7.15 |

- Aggregate: both candidates 0/12 train exact matches and 0/12 OOD exact matches. Mean final losses were 1.8644 (A) and 1.8666 (B). Mean CPU time was 3.08 seconds/seed (A) and 8.14 seconds/seed (B).
- Teacher-forced exact match was zero for all 12 candidate/seed/split combinations. Candidate B had some partial-byte correctness in two seeds; Candidate A had zero byte accuracy in all six split reports.
- Interpretation: loss decreased substantially, but neither candidate memorized the four-example copy set. Candidate B's partial-byte accuracy did not yield a complete output and came at about 2.64× the CPU time. Neither candidate passes the micro-task gate.
- Decision: do not promote A or B. Add literal generated outputs to subsequent reports and run a stricter one-example 500-step overfit test to isolate whether the issue is multi-example fitting, optimization, or the model/trainer interface. The symbolic oracle is not a learned baseline.


## Single-example copy memorization completed (2026-12-10)

- Workflow: [48477792585](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48477792585).
- Evaluated revision: `e14a5783ad326e1e1955233678039dc852cbd400`.
- All 13 jobs passed: foundation validation, six 200-step four-example runs, and six 500-step single-example runs. All 12 reports and checkpoints were downloaded and inspected.
- Single-example protocol: A/B, seeds 17/29/43, one training prompt, one disjoint OOD prompt, 500 steps, learning rate 1e-3, 129,600 trainable parameters.
- Every run memorized its one training sample exactly (6/6 total), but every run failed the disjoint OOD sample (0/6 total).

| Candidate | Seed | Initial loss | Final loss | Train EM | OOD EM | Mean runtime |
|---|---:|---:|---:|---:|---:|---:|
| A | 17 | 5.5053 | 0.1193 | 1/1 | 0/1 | 1.72 s |
| A | 29 | 5.7055 | 0.0007 | 1/1 | 0/1 | 1.70 s |
| A | 43 | 5.5855 | 0.0006 | 1/1 | 0/1 | 2.12 s |
| B | 17 | 5.5351 | 0.5276 | 1/1 | 0/1 | 5.60 s |
| B | 29 | 5.4739 | 0.0014 | 1/1 | 0/1 | 5.08 s |
| B | 43 | 5.3510 | 0.3364 | 1/1 | 0/1 | 4.24 s |

- Both candidates achieved 100% teacher-forced train byte accuracy, but OOD exact match remained zero. The literal predictions repeatedly reproduced the one training answer for the different OOD payload.
- A averaged about 1.85 seconds/run; B averaged about 4.97 seconds/run (about 2.69× slower on this hosted CPU configuration).
- Decision: the trainer/model path can memorize a single prompt-answer pair. It has not learned the general copy operation. Four-example runs at 200 steps also scored 0/12 train and 0/12 OOD for both candidates. The next test increases the four-example budget to 1000 steps and forces single-thread deterministic CPU execution to separate insufficient optimization from unstable execution.

## Four-example repeat-run diagnostics (2026-12-10)

- The second workflow's six 200-step four-example reports include literal generations. Exact match remained 0/12 train and 0/12 OOD.
- Observed failure modes included a repeated fixed string across all prompts (for example, `ZZX` or `ZZZZZZZZ`) and empty generations. This is output collapse, not copying.
- The same seed-17 A run had a different final loss in the repeat run than the earlier run despite identical initial loss to displayed precision. This indicates the current experiment setup needs a deterministic execution audit before interpreting small loss differences. The next runner revision pins CPU execution to one thread and enables deterministic algorithms.
- Added a six-job 1000-step four-example matrix (A/B × seeds 17/29/43). Results are pending.


## Deterministic 1000-step four-example rerun (2026-12-10)

- Workflow: [48478497561](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48478497561).
- Evaluated revision: `db30e9bb4cc91bc0858b4bd55fa430f5ef6a24f6`.
- All 19 jobs passed, including foundation validation and all 18 A/B diagnostic jobs (six 200-step, six 500-step single-example, six 1000-step four-example runs).
- The six 1000-step four-example artifacts were downloaded and inspected. Each candidate had four train examples and four disjoint OOD examples, 129,600 trainable parameters, AdamW 1e-3, one CPU thread, deterministic algorithms enabled.
- Results:

| Candidate | Seed | Initial loss | Final loss | Train EM | OOD EM | Train TF byte accuracy | OOD TF byte accuracy | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 17 | 5.4854 | 0.8589 | 1/4 | 0/4 | 50.00% | 9.09% | 9.71 |
| A | 29 | 5.6047 | 0.9699 | 1/4 | 0/4 | 41.67% | 9.09% | 8.76 |
| A | 43 | 5.5231 | 1.0775 | 0/4 | 0/4 | 33.33% | 0.00% | 12.79 |
| B | 17 | 5.4944 | 0.8930 | 0/4 | 0/4 | 41.67% | 0.00% | 32.67 |
| B | 29 | 5.4405 | 2.0197 | 0/4 | 0/4 | 0.00% | 0.00% | 21.38 |
| B | 43 | 5.4125 | 1.9438 | 0/4 | 0/4 | 33.33% | 0.00% | 33.53 |

- Aggregate: A train exact match 2/12, OOD 0/12; B train 0/12, OOD 0/12. Mean runtime: A 10.42s/run, B 29.19s/run.
- Literal generations show output collapse: A seeds 17/29 repeatedly emitted a single memorized training string for all inputs; A seed 43 emitted repeated X; B seed 17 emitted a fixed string, B seed 29 emitted empty strings, and B seed 43 emitted repeated X bytes.
- Interpretation: increasing the budget from 200 to 1000 steps does not produce multi-example copying. A can occasionally memorize one item from a four-example set; neither candidate generalizes to held-out combinations. B remains substantially slower.
- Added a standard GRU control with 129,104 trainable parameters (0.38% below the 129,600 target), using byte embeddings, a one-layer GRU, and a byte output head. The next three-seed experiment uses the same four-example task, 1000 steps, AdamW 1e-3, deterministic single-thread CPU execution.


## Standard GRU control completed (2026-12-10)

- Workflow: [48479285653](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48479285653).
- Evaluated revision: `9dd1220e22427f9ad672eea552a0fb13d6f5ec23`.
- All three GRU training matrix jobs completed successfully and their JSON reports/checkpoints were inspected.
- Control architecture: byte embedding (256×88), one-layer GRU (hidden=120), linear byte output head; 129,104 trainable parameters, 0.38% below A/B's 129,600.
- Protocol: seeds 17/29/43; four train examples and four held-out OOD sequences; 1000 AdamW steps at 1e-3; one CPU thread; deterministic algorithms.
- Results:

| Seed | Initial loss | Final loss | Train EM | OOD EM | OOD teacher-forced byte accuracy | Seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 5.5832 | 0.00168 | 4/4 | 0/4 | 18.18% | 14.05 |
| 29 | 5.5252 | 0.00170 | 4/4 | 0/4 | 45.45% | 9.80 |
| 43 | 5.5368 | 0.00200 | 4/4 | 0/4 | 27.27% | 6.61 |

- Aggregate: 12/12 train exact matches, 0/12 OOD exact matches. Train teacher-forced byte accuracy was 100% in all three seeds.
- Interpretation: the standard GRU control consistently memorizes the four training examples, while A/B do not reliably do so at 1000 steps. However, GRU does not generalize to unseen sequence combinations either. This points to a gap between prompt-conditioned memorization and algorithmic copying, rather than a simple optimizer or evaluator failure.
- CI lint initially failed only because the new GRU import was out of Ruff's required order; all pytest/smoke checks and all three GRU experiment jobs passed. Import order was corrected in the follow-up commit.


## Copy benchmark symbol-coverage correction (2026-12-10)

- Audit finding: the previous four-example copy split sampled payloads randomly from a shared eight-symbol alphabet. Although train and OOD shared the same *possible* alphabet, a particular training sample was not guaranteed to expose every symbol. Consequently, a held-out example could still contain a symbol absent from that run's training examples.
- Updated multi-example split construction to select a deterministic symbol-covering training subset, then select a disjoint OOD subset that independently covers the same eight symbols. The four-example probe now tests recombination of seen symbols, rather than accidentally mixing recombination with unseen-symbol prediction.
- Historical one-example probes retain their single-example semantics; symbol coverage is enforced for multi-example probes (the four-example comparison is the target protocol).
- Added regression tests asserting full alphabet coverage on both splits, disjoint payloads, and the expected payload length.
- This is a benchmark correction, not a model-performance result. The A/B/GRU results from the earlier protocol remain historically valid for that earlier split definition and must not be pooled with reruns under the corrected protocol.


## Corrected shared-symbol copy benchmark: matched 1000-step comparison (2026-12-10; Run 48488997077)

- Workflow: [48488997077](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48488997077), evaluated revision `67f4a4ed867ee7578d50e335c9b82b5ae6d161ac`.
- All 22 jobs passed. The corrected multi-example split guarantees that both train and OOD independently cover the same eight-symbol alphabet, while payloads remain disjoint.
- Downloaded and inspected the nine directly comparable reports: A/B/GRU × seeds 17/29/43. Every run used four train examples, four OOD examples, 1000 AdamW steps, learning rate 1e-3, deterministic single-thread CPU execution, and the same copy-suite generator.
- Parameter counts: A 129,600; B 129,600; GRU 129,104 (0.38% below A/B).

| Candidate | Seed | Initial loss | Final loss | Train EM | OOD EM | Train TF byte accuracy | OOD TF byte accuracy | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 17 | 5.4888 | 1.0737 | 1/4 | 0/4 | 25.00% | 16.67% | 8.97 |
| A | 29 | 5.6136 | 0.9619 | 1/4 | 0/4 | 41.67% | 16.67% | 18.83 |
| A | 43 | 5.5629 | 0.9810 | 0/4 | 0/4 | 41.67% | 18.18% | 18.48 |
| B | 17 | 5.4764 | 1.1047 | 1/4 | 0/4 | 25.00% | 16.67% | 37.68 |
| B | 29 | 5.4336 | 1.3290 | 0/4 | 0/4 | 33.33% | 8.33% | 29.82 |
| B | 43 | 5.4232 | 1.6362 | 0/4 | 0/4 | 16.67% | 18.18% | 42.98 |
| GRU | 17 | 5.5387 | 0.00182 | 4/4 | 0/4 | 100.00% | 25.00% | 10.96 |
| GRU | 29 | 5.5178 | 0.00177 | 4/4 | 0/4 | 100.00% | 25.00% | 9.94 |
| GRU | 43 | 5.5151 | 0.00203 | 4/4 | 0/4 | 100.00% | 27.27% | 14.53 |

- Aggregate exact match: A 2/12 train, 0/12 OOD; B 1/12 train, 0/12 OOD; GRU 12/12 train, 0/12 OOD. All nine runs failed OOD exact match.
- Mean runtime per seed: A 15.43s, B 36.83s, GRU 11.81s. Runtime is specific to GitHub-hosted CPU runners and is not a general hardware benchmark.
- Interpretation: the corrected split removes the missing-symbol confound for the multi-example comparison. GRU reliably memorizes the four training mappings, but none of the three models demonstrates held-out sequence-copy generalization. A/B do not reach stable train-set memorization under this budget; B is slowest in this implementation.
- Decision: GRU is the current memorization control, not a promoted generalizing architecture. Do not rank the 100 blueprints from this one micro-task. Next isolate the algorithmic operation with a deterministic character-level identity/copy task whose training data exhaustively covers each input symbol, then test held-out combinations and length extrapolation separately. Keep the same seeds, step budget, optimizer, and exact-match decoder across candidates.
- This is a synthetic microbenchmark only; it does not constitute real-corpus pretraining or evidence of a trained 97.6M base model.


## Symbol-composition benchmark audit and variable-length correction (2026-12-10; Run 48490497095)

- The 30-job workflow completed successfully; all nine symbol-copy reports and checkpoints were downloaded and inspected.
- Initial protocol result: A and B each reached 3/24 single-symbol train exact matches across three seeds; GRU reached 24/24. All candidates scored 0/72 OOD exact matches.
- Critical protocol flaw: every training target was one symbol, so EOS was always the correct next token after one output byte. OOD targets required 2–4 output bytes. The autoregressive decoder therefore learned a stop-after-one-symbol behavior; this is a train/eval target-length mismatch, not a clean test of compositional generalization.
- The initial symbol-composition result is retained as a diagnostic of the flawed protocol and must not be used to claim architecture-level inability to compose.
- Corrected builder: retain eight single-symbol examples for exhaustive alphabet coverage, add 64 disjoint multi-symbol training sequences spanning lengths 2, 3, and 4, and evaluate on separately held-out 2–4-symbol sequences. This exposes variable-length EOS behavior during training while preserving held-out sequence compositions.
- Added tests for full symbol coverage, variable target lengths, deterministic generation, disjoint train/OOD payloads, and held-out length range.
- Next rerun A/B/GRU × seeds 17/29/43 with the same 2000-step budget. Interpret exact-match and teacher-forced byte accuracy together; inspect output lengths and EOS decisions. No architecture ranking until the corrected protocol is evaluated.
