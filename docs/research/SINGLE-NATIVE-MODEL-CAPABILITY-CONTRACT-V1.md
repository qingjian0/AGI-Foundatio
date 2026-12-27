# Single Native Model Capability Contract V1

**Status:** research contract proposal; no architecture or model has passed this contract.
**Working base:** research/agi-10m-1000-architecture-v2
**Goal:** select and improve one from-scratch native model that combines language understanding, long-context use, reasoning, memory, planning, transfer, and calibrated uncertainty in one deployable model.

## 1. Target definition

The target is one end-to-end trained model checkpoint. It may contain multiple internal operators, recurrent state, attention, learned memory, or other mechanisms. All learned components used for the capability claim must belong to the same model and be counted in its parameter and compute reports.

The target does not require a particular architecture, tokenizer, parameter count, training framework, or objective. Those are experimental variables. External pretrained models, separate learned specialist models, and retrieval services cannot be used to support the core-model score. If a future system uses tools or external memory, report it as a separate augmented-system result.

A configured context window is not effective context. Report the actual token/byte distance at which the model can still find, combine, and reason over relevant evidence.

## 2. Current evidence and gaps

The repository has two distinct evidence tracks:

- Foundation A/B are exact 129,600-parameter byte models with a small deterministic cognitive-task trainer. They are mechanism probes, not final language-model candidates.
- Four approximately 100M byte-model families have parameter and execution checks. Matched-budget training and capability comparison have not selected a winner.
- The Top-30 and 1,000-candidate results are screening/implementation evidence, not a general-intelligence ranking.
- The existing cognitive benchmark is narrow and synthetic. The current 100M trainer is next-byte prediction and does not train or report the cognitive task suite.
- SentencePiece and UTF-8 byte routes use different token contracts. Their token counts and nominal context lengths cannot be compared directly.

References: docs/cognitive-benchmark-v0.md; docs/task-training-harness.md; docs/research/AGI-100M-MATCHED-FAMILY-REFERENCE-CANDIDATES-V1.md; docs/research/TOP30-UNIFIED-RESEARCH-STATUS-V1.md on the Top-30 research branch.

## 3. Capability matrix

Every candidate report must publish the complete matrix. Do not collapse it into one score that hides a weak capability.

| Capability | Required measurements | Generalization split |
|---|---|---|
| Language modeling | Validation loss in the native tokenizer, held-out perplexity or bits-per-byte, loss by language/domain | Documents and sources held out by document, not by random chunk |
| Language understanding | Answer correctness, evidence localization, entailment/contradiction, paraphrase consistency, abstention calibration | New entities, phrasings, domains, and compositional forms |
| Long context | Retrieval and multi-hop accuracy at multiple evidence positions and distractor densities; quality by context length | Evaluate beyond the longest training length; use hidden placement seeds and document-level holdouts |
| Compositional reasoning | Rule-chain depth, variable binding, algorithmic length extrapolation, consistency under equivalent rewrites | Hold out operators, compositions, and lengths |
| Causal/world modeling | Prediction under interventions, hidden-variable identification, counterfactual consistency, prediction after mechanism changes | Hold out mechanisms and intervention combinations |
| Planning/action | Goal completion and path cost under obstacles, partial observation, and changing constraints | Hold out map families and dynamics |
| Memory/continual learning | Delayed recall, interference, retention after sequential tasks, new-task acquisition without catastrophic forgetting | Hold out facts, sequences, and task order |
| Transfer/self-correction | Cross-domain transfer, error detection, correction quality, confidence calibration | Hold out task families and domains |

For synthetic tasks, disclose that the result is synthetic and keep a generator-independent or human-authored evaluation slice. Synthetic success alone is not evidence of broad intelligence.

## 4. Matched comparison contract

Architecture, tokenizer, and training objective may vary, but each comparison must state which variable is being changed.

1. Start from the same approved raw source documents and document-level train/validation/test split.
2. Record source revision, license decision, source/document IDs, filtering, deduplication, split hashes, and contamination checks.
3. For tokenizer comparisons, encode the same raw documents and report bytes, native tokens, token-to-byte ratio, sequence truncation, and effective context in both native tokens and raw bytes.
4. Match total accelerator time or measured training FLOPs for the primary comparison. Also report parameters, processed native tokens, raw bytes seen, optimizer updates, peak memory, throughput, and inference latency. Equal steps alone are not a compute match.
5. Include a next-token-only baseline and each proposed cognitive/objective change as an ablation. All tasks must be learned and evaluated by the same checkpoint; no separate task head is permitted unless it is part of the single checkpoint and counted.
6. Use at least five independent training seeds for a promotion claim where compute permits. Publish per-seed results, confidence intervals, failure cases, and the exact commit/data/config hashes.
7. Keep a final hidden evaluation set. Do not use it to tune architecture, prompt templates, mixture weights, or stopping rules.

## 5. Long-context protocol

Run all context lengths supported by the actual model, with a ladder such as 2K, 4K, 8K, 16K, and 32K when feasible. The ladder is a measurement plan, not a requirement to claim unsupported lengths.

For each length, report:

- evidence position as a fraction of context and as native-token/raw-byte offset;
- single-hop retrieval, multi-hop evidence composition, contradiction resolution, and distractor density;
- accuracy and calibration by position, not only an overall mean;
- the longest training context and whether evaluation length is in-distribution or extrapolated;
- peak memory, tokens per second, and prefill/decode latency.

A context length is “usable” only where the capability metrics remain above the preregistered task threshold across positions and seeds. The advertised maximum sequence length is not a substitute.

## 6. Single-model training hypothesis

Treat training objective and curriculum as variables, not assumptions. Compare a next-token-only baseline with controlled mixtures of:

- approved natural-language/code/science/math data;
- instruction/query-response examples encoded in the same native stream;
- multi-hop evidence and compositional reasoning traces;
- prediction of state transitions and outcomes from observations/actions;
- delayed-memory and continual-learning episodes.

All examples must train the same model checkpoint. Measure both capability gains and regressions in language loss, long-context use, transfer, and calibration. Report mixture weights and actual compute allocated to every component. Preserve a no-cognitive-objective baseline so improvement can be attributed.

## 7. Promotion rule

A candidate is eligible for promotion only when:

- the exact architecture, tokenizer, data release, training configuration, and evaluation suite are reproducible;
- it completes the same matched compute budget as its baselines;
- it improves the preregistered macro capability score on held-out evaluations across seeds, with uncertainty intervals reported;
- it has no unreported collapse in language understanding, long-context performance, reasoning, calibration, or continual learning;
- long-context claims are supported by the position-by-length matrix;
- an independent rerun or a clear path to independent replication is published.

A candidate can be the current best model without being called AGI. The report must state exactly which capabilities were measured and which remain unverified.

## 8. Immediate execution sequence

1. Keep the four 100M family candidates and the Foundation A/B models as distinct baselines; do not choose a winner from engineering smokes.
2. Reconcile the SentencePiece and byte data contracts using the same raw documents before locking a tokenizer.
3. Extend the task suite with held-out long-context, multi-hop, mechanism-shift, obstacle-planning, and continual-learning cases.
4. Build one architecture-neutral evaluator that runs the capability matrix on any single checkpoint and writes a hash-pinned report.
5. Add a unified native-model training route that can interleave language and cognitive data inside one checkpoint, retaining next-token-only and component ablations.
6. Use measured free-GPU throughput to choose the largest feasible parameter/data/context point; increase scale only when the capability and loss curves justify it.
7. Promote only from held-out, matched-compute evidence; preserve negative results.

## 9. Current decision

No architecture, tokenizer, model size, or training method is selected by this contract. The immediate research deliverable is a shared evaluation and promotion path. Once it produces comparable evidence, choose the single model that performs best across the capability matrix within available training compute.
