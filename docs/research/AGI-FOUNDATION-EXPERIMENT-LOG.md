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

