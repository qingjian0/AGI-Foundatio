# Research plan v2: evidence-first architecture selection

**Status:** revised research plan; specification only. No new model training is claimed.  
**Supersedes:** the decision sequence in TOP30-ARCHITECTURE-FUSION-V1.md. The earlier fusion document remains a useful hypothesis catalogue, not the active execution plan.

## Executive decision

Do not fuse the top-30 architectures yet. The next milestone is to establish a trustworthy retrieval mechanism benchmark and a runnable, inference-complete mechanism ablation. Only after the retrieval path works should the project compare HIE, EPI, and their fusion. Then validate on independently authored Chinese/English tasks before selecting a pretraining architecture.

The current evidence does not justify choosing HIE-005 as a foundation-model architecture or F2 (HIE+EPI+PTR) as a winner.

## 1. Evidence audit and corrections

### What is established

- G3 v1.1 completed 200/200 candidates, 1,000 reports, five seeds, and five synthetic tasks.
- The Top 30 contains 16 episodic-memory, 11 hierarchical-memory, and 3 transformer candidates.
- HIE-005 leads the synthetic five-task macro at 53.25%; EPI-005 is seventh at 50.63%.
- All 200 candidates score 0% on delayed-retrieval OOD exact match even after the v1.1 key-width correction.
- The factorized diagnostic completed 7/7 jobs. EPI-005 has 31.83% OOD key localization, 0% exact value copy, and 0% joint exact match. V2-024 has 28.90%, 0.0386%, and 0%, respectively.
- The earlier mechanism pilot's four jobs all failed before training. Its tests passed, but no training metrics were produced.

### What must not be inferred

- A high macro score does not establish balanced capability: selective-unknown is near ceiling while retrieval and grid planning are weak.
- The v1.1 delayed-retrieval result is not the same as the v1 benchmark-format bug. v1.1 fixed the key-width confound, yet the task still yields zero across the portfolio. Treat this as an unresolved task/model/evaluation failure, not as a corrected success.
- The Top-30 family counts do not prove that combining HIE and EPI will help.
- An auxiliary pointer loss is not evidence of a usable pointer-copy decoder. The inference path must actually invoke the learned pointer distribution.
- Synthetic byte-copy performance is not Chinese language modeling, code generation, mathematical reasoning, or general intelligence.

## 2. Revised research questions

Answer these in order:

1. **Benchmark validity:** Can a trivial symbolic lookup baseline solve the task, and do train/OOD splits isolate the intended generalization?
2. **Mechanism validity:** Can the system select the correct fact and copy its exact value at inference time?
3. **Learning validity:** Does a learned model outperform non-neural baselines on held-out key-value assignments and format shifts?
4. **Architecture contribution:** Does HIE, EPI, or HIE+EPI improve the mechanism under matched parameters and data?
5. **Transfer:** Does the validated mechanism improve independently authored Chinese/English retrieval and long-context tasks?
6. **Foundation-model readiness:** Does the chosen architecture improve next-token modeling, code, math, and throughput at the intended scale?

No later question is used to bypass a failed earlier gate.

## 3. Workstream A — benchmark and baseline audit

### A1. Build a benchmark contract

For each example, persist a manifest containing:
- prompt, target, fact list, queried key, target fact index, target value span;
- split, seed, generator version, format version, and content hash;
- fact count, key/value lengths, target position, distractor similarity, context length.

Create four disjoint evaluation regimes:
- IID: new examples from the training generator and namespace.
- Assignment OOD: unseen key-value assignments with matched syntax and lengths.
- Format OOD: new separators, ordering, whitespace, and templates.
- Compositional OOD: paraphrased query and distractors, with held-out combinations.

Split by assignment groups, not individual rows, to prevent the same key-value pair or template instance leaking across splits.

### A2. Mandatory baselines

Run these before neural architecture comparisons:
- exact symbolic dictionary lookup (upper-bound sanity check);
- direct string/regex parser (format-sensitive baseline);
- random fact selection;
- positional heuristic;
- lexical-overlap retrieval;
- nearest-key embedding retrieval;
- oracle fact locator + exact source-span copier.

The symbolic and oracle baselines should solve the benchmark by construction. If they do not, the task generator, parser, or metric is defective.

### A3. Expand the stress matrix

Retain the original 4/8/12 facts and 2/4/6-digit values for comparability, then add:
- 16/24/32 facts;
- variable-length alphanumeric and UTF-8 values;
- repeated values attached to different keys;
- near-duplicate keys and hard-negative facts;
- front/middle/end plus randomized position;
- short and long contexts with distractor paragraphs;
- multiple query phrasings and multi-hop lookup.

Keep assignment OOD and format OOD as separate headline metrics.

## 4. Workstream B — repair and redefine mechanism experiments

The current pilot is not ready for a full seed sweep. Before rerunning it, audit the actual execution and inference contracts.

Required implementation checks:
1. Every module import works from a clean GitHub Actions checkout and from an installed package.
2. Each arm executes a forward/backward/optimizer step in a minimal smoke test.
3. Each auxiliary head has an explicit, tested call signature and finite gradients.
4. Position supervision predicts the correct fact independently of list position shortcuts.
5. Pointer supervision maps target value bytes to source prompt bytes with an explicit byte/token index conversion.
6. The inference decoder consumes the pointer scores and copy/generate gate. A pointer head trained only as an auxiliary loss but omitted at inference is not a copy model.
7. Gold target values are never inputs to the pointer head; only prompt/source representations and the query state are available.
8. Evaluation reports both model-generated output and pointer-selected source spans, plus whether the final answer actually used the pointer.
9. Test UTF-8 offsets, repeated values, missing keys, ambiguous keys, and out-of-range pointers.

### Revised arms

| Arm | Inference path | Training objective | Purpose |
|---|---|---|---|
| B0 | Autoregressive decoder | Next-byte/token loss | Neural baseline |
| B1 | Learned locator + autoregressive decoder | B0 + localization loss | Isolate fact selection |
| B2 | Learned locator + pointer-copy decoder | B0 + pointer/copy loss | Test actual exact copying |
| B3 | Locator + pointer-copy + generation gate | B0 + localization + copy + gate losses | Test selective copy vs generation |

Keep B0–B3 on the same base encoder, data manifests, initialization seeds, and training budget. Report auxiliary parameters separately and include a parameter-matched comparison.

### Pilot gates

- Gate B0: clean-checkout smoke test, one batch overfit, finite gradients, saved/reloaded checkpoint, identical inference output.
- Gate B1/B2: unit tests for labels, source spans, and inference integration; overfit a tiny deterministic dataset to near-perfect accuracy.
- Gate B3: verify gate behavior on answerable, absent-key, and ambiguous-key examples.
- Only after all gates pass, run paired seeds 17/29/43. Add more seeds if paired confidence intervals remain broad.

Do not run the old 12-job sweep merely because the workflow is green; first verify that the experiment is measuring the intended inference mechanism.

## 5. Workstream C — architecture comparison after mechanism validation

Use a compact, controlled shortlist rather than the full Top 30:

| Architecture | Role | Reason |
|---|---|---|
| HIE-005 | Hierarchical baseline | Highest G3 v1.1 macro |
| EPI-005 | Episodic baseline | Strong retrieval-pilot macro and diagnostic comparator |
| HIE-lite + EPI | Fusion candidate | Tests complementary memory organization |
| Small Transformer | Non-memory control | Tests whether explicit memory is necessary |

Do not treat V2-024's grid score or the family ranking as proof of general capability. Add a separate grid/planning track only after a valid symbolic planner baseline and a more informative planning benchmark exist.

### Comparison controls

- Match trainable parameter count within ±5% where practical.
- Hold data manifests, optimizer, token budget, initialization seeds, and decoder fixed.
- Report trainable parameters, active parameters, external memory slots, bytes per slot, peak RAM, throughput, and latency separately.
- Evaluate retrieval, composition, causal intervention, grid planning, and abstention independently; publish a Pareto table instead of relying only on one macro average.
- Use paired seed differences and confidence intervals. Do not promote on one seed or a tiny byte-accuracy gain.

## 6. Workstream D — transfer validation

After a mechanism and architecture pass the synthetic gates, create independent test sets for:
- Chinese factual retrieval with paraphrased queries and distractor passages;
- English factual retrieval under the same protocol;
- multi-hop retrieval and temporal updates;
- long-context retrieval with repeated/contradictory facts;
- code symbol and API documentation lookup;
- mathematical definition/constant lookup;
- abstention when facts are absent or conflicting.

Data authorship, test templates, and test manifests must be separated from training-data generation. Compare against a plain Transformer baseline, BM25/lexical retrieval, and an external retrieval oracle where applicable.

## 7. Workstream E — foundation-model readiness

Only after Workstream D succeeds should architecture selection move to the 0.1B model track.

Required readiness report:
- Chinese/English tokenizer and byte fallback behavior;
- corpus provenance, deduplication, contamination checks, and quality tiers;
- train/validation/test split policy;
- parameter count and memory estimate;
- training tokens, steps, batch, optimizer, schedule, and checkpoint cadence;
- loss curves and held-out perplexity;
- Chinese/English language tasks, code and math evaluations;
- inference latency, tokens/second, peak RAM/VRAM, and reproducible environment.

The small synthetic models are mechanism probes, not miniature proof that a 0.1B model will work.

## 8. Execution order and stop/go gates

| Order | Deliverable | Go condition |
|---:|---|---|
| 0 | Evidence ledger and run audit | Every claim linked to code, manifest, workflow, and artifact |
| 1 | Benchmark contract + symbolic/oracle baselines | Baselines solve expected cases; splits verified disjoint |
| 2 | Clean mechanism runner + inference pointer path | All smoke, overfit, reload, and leakage tests pass |
| 3 | Paired-seed B0–B3 mechanism experiment | Repeatable OOD exact-copy and joint-match improvement |
| 4 | HIE/EPI/Transformer controlled comparison | Matched-budget paired results with task-level Pareto analysis |
| 5 | Independent Chinese/English/code/math transfer | Gains reproduce outside synthetic generator |
| 6 | 0.1B architecture and training plan freeze | Full readiness report and reproducible resource estimate |

If a gate fails, fix that gate; do not increase candidate count or add more modules.

## 9. Immediate next actions

1. Mark the previous retrieval pilot as **failed before training**, with 9 unit tests passed but no experiment artifacts.
2. Inspect the current runner's import behavior and auxiliary-head call/inference integration in a clean checkout.
3. Add a symbolic lookup and oracle pointer baseline plus manifest-level split validation.
4. Redesign B0–B3 so the trained pointer head is part of actual decoding.
5. Run one deterministic overfit smoke test before any multi-seed job.
6. Replace the previous fusion-first execution order with this evidence-first sequence.

## 10. Decision

**Current winner:** none.  
**Best synthetic macro candidate:** HIE-005, only within G3 v1.1's narrow benchmark.  
**Retrieval baseline candidate:** EPI-005, only as the diagnostic reference.  
**Fusion candidate:** HIE-lite + EPI + inference-integrated pointer, pending all mechanism gates.  
**Foundation-model architecture:** not selected.  
**0.1B pretraining:** not started.

This plan intentionally prioritizes a correct, measurable capability over a larger architecture search.
