# Top-30 architecture fusion study v1

**Status:** research specification; no fused model has been instantiated or trained.  
**Evidence base:** G3 v1.1 top-30 results and the corrected retrieval diagnostic.  
**Target budget:** approximately 129,600 trainable parameters, matching the candidate search budget.

## 1. Evidence from the top 30

The top 30 are dominated by episodic-memory and hierarchical-memory candidates (16 and 11 entries respectively); only three are transformer candidates. HIE-005 is the aggregate leader at 53.25%, while EPI-005 is seventh at 50.63%. The task profile is highly uneven:

- Delayed-retrieval OOD exact match is 0% for every top-30 candidate.
- Causal-intervention OOD is comparatively strong for the leading HIE candidates (HIE-005: 90.63%).
- Composition is strong across EPI/HIE candidates (EPI-005: 67.50%).
- Grid planning is weak overall; V2-024 leads the top 30 at 15.00%.
- Selective-unknown is near ceiling for most candidates and has limited discriminative value in this run.

The corrected factorized diagnostic further shows that EPI-005 localizes the queried key at 31.83% OOD but has 0% exact value-copy and 0% joint exact match. V2-024 has 28.90% localization, 0.0386% exact copy, and 0% joint exact match. This points to a specific missing operation: reliable content-addressed selection followed by exact source-span copying.

These are synthetic screening results. They do not establish natural-language, code, mathematics, or general-purpose capability.

## 2. Fusion hypothesis

Use a **hierarchical controller as the coordinating backbone**, an **episodic key-value store as the factual memory substrate**, and a **small retrieval/pointer interface** for source-span selection and copying. Keep causal/compositional reasoning as a compact conditional computation path rather than a second full backbone.

The design principle is to fuse complementary operations, not to concatenate the parameter-heavy internals of the winning candidates.

### Proposed module graph

1. Byte/token embedding and compact sequence encoder.
2. Hierarchical controller with working and episodic tiers; consolidation is gated and infrequent.
3. Episodic key-value memory:
   - write: gated key/value insertion;
   - read: normalized content similarity plus top-k shortlist;
   - update/eviction: explicit age/use metadata, not hidden destructive overwrite.
4. Retrieval interface:
   - query projection from the current hidden state;
   - key localization over stored facts;
   - pointer distribution over source value spans;
   - copy/generate gate that can choose exact copying or normal autoregressive generation.
5. Lightweight reasoning adapter for supplied-rule composition and causal interventions.
6. Shared output projection; all modules use a common hidden width.

## 3. Candidate fusion variants

| ID | Variant | Composition | Main question |
|---|---|---|---|
| F0 | HIE control | HIE-005-style hierarchical controller only | Reproduce the strongest aggregate baseline |
| F1 | HIE+EPI | Hierarchical controller + episodic key-value read/write | Does explicit episodic storage improve fact access? |
| F2 | HIE+EPI+PTR | F1 + key-localization and source-span pointer/copy head | Does explicit pointer supervision fix exact copying? |
| F3 | EPI+HIE-lite | EPI-005-style memory with a smaller hierarchical controller | Is the gain from memory organization rather than controller size? |
| F4 | F2+REASON | F2 + small causal/composition adapter | Can reasoning improve without damaging retrieval? |
| F5 | F2+GATE | F2 + learned read/write/copy gates and confidence abstention | Can routing reduce interference and unsupported answers? |

F0 is the control, not a fusion. F1 isolates the memory combination. F2 isolates the missing retrieval/copy operation. F4 and F5 are later-stage variants and must not be trained before F1/F2 pass their gates.

## 4. Parameter and runtime budget

The hard comparison budget is 129,600 trainable parameters with a tolerance of ±5% for the primary experiment. Report total parameters, active parameters per token, memory capacity, and runtime state separately.

Budget allocation target for F2:

| Component | Target share | Design constraint |
|---|---:|---|
| Shared embedding/sequence encoder/output | 40–50% | One shared representation; no duplicate language backbone |
| Hierarchical controller | 15–20% | Small controller; shared projections across tiers |
| Episodic key/value projections and gates | 15–20% | Slot vectors are runtime state, not counted as trainable parameters |
| Localization and pointer/copy heads | 8–12% | Pointer scores operate over encoded source spans |
| Normalization, routing and remaining adapters | 5–10% | Keep routing sparse and measurable |

These are allocation targets, not measured parameter counts. The implementation must produce an exact parameter inventory before training. If the graph exceeds budget, reduce duplicated projections and controller width before reducing memory slots or pointer resolution.

Runtime memory must be reported separately: number of slots, bytes per slot, key/value width, top-k, eviction policy, and peak resident memory. Do not present external memory capacity as trainable parameters.

## 5. Experimental sequence

### Stage A — graph and implementation audit

- Instantiate F0, F1, F2 with identical shared encoder width and matched parameter budgets.
- Verify tensor shapes, causal masking, no future-token access, no target-value leakage, and exact source-span indexing.
- Unit-test that the pointer head sees source representations and query state, never the gold answer as an input.
- Verify that copy mode can reproduce arbitrary source byte spans, including repeated values and UTF-8 multi-byte text.
- Measure parameters, peak memory, tokens/second, and inference latency.

### Stage B — synthetic mechanism pilot

Use paired seeds 17, 29, 43 and identical per-seed train/OOD manifests across F0–F2. Begin with a short smoke run, then a small overfit test, then the pilot.

Primary metrics:
- OOD exact value-copy match;
- OOD joint exact match (correct fact and exact value).

Secondary metrics:
- key localization;
- byte accuracy;
- train/OOD gap;
- performance by fact count, target position, value length, and context length.

The primary data split must keep train/OOD identifiers disjoint while preserving formatting and value-width parity. Add a separate format-shift split; do not blend it into the primary OOD score.

### Stage C — promotion gate

F1 is retained only if it improves OOD localization and does not regress exact-copy/joint-match relative to F0. F2 is promoted only if it improves both OOD exact-copy and joint exact-match on at least two of three paired seeds, has a positive mean paired difference, and does not materially regress localization.

A higher byte-accuracy score without exact-copy/joint-match improvement is not sufficient. Training loss reduction alone is not a promotion criterion.

### Stage D — broadened capability validation

Only after a mechanism passes Stage C, evaluate on independently authored Chinese and English natural-language fact retrieval, multi-hop retrieval, paraphrased queries, long-context distractors, code symbol lookup, and mathematical fact lookup. Include lexical-overlap and symbolic-oracle baselines. Keep data authorship and test manifests separate from the training generator.

Grid planning remains a separate weakness. Do not add a large planning module to F2 until an independent planner baseline and a more informative grid benchmark establish what operation is missing.

## 6. Expected failure modes and controls

| Failure mode | Diagnostic |
|---|---|
| Position shortcut | Randomize key assignment independently of fact position; stratify by target position |
| Copy-head leakage | Perturb target labels while holding prompt fixed; inspect pointer inputs |
| Memory overwrite | Track write collisions, slot age, and retrieval recall before/after updates |
| Similar-key confusion | Add hard negatives with near-identical keys and values |
| Copy/generate gate collapse | Report copy rate, generation rate, and exact match by answer type |
| Parameter confound | Match total parameter budgets and report active parameters |
| Benchmark overfit | Add separately authored natural-language and format-shift tests |
| Controller interference | Compare F1/F2 against F0 with paired initialization and data hashes |

## 7. Current decision

**Primary research candidate: F2 (HIE+EPI+PTR).**  
**Control: F0 (HIE-005-style).**  
**Intermediate ablation: F1 (HIE+EPI).**

This is a hypothesis-driven fusion shortlist, not a new ranking. No fused candidate has earned a score yet. The next implementation task is a budget-matched graph compiler/instantiation path for F0–F2 and a test suite for memory read/write and pointer-copy invariants. The previous retrieval-ablation pilot failed before training because the runner could not import the `scripts` package; that infrastructure issue must be fixed before interpreting any fusion result.

## References

- [G3 v1.1 full 200-candidate report](ARCHITECTURE-G3-200.md)
- [Factorized retrieval diagnostic results](RETRIEVAL-DIAGNOSTIC-RESULTS-V1.md)
- [Retrieval mechanism ablation protocol](RETRIEVAL-MECHANISM-ABLATION-V1.md)
