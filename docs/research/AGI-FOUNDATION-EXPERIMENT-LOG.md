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
