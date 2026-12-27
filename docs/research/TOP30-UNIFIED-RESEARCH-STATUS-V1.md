# Top-30 unified architecture research — status and execution plan v1

**Status:** canonical Top-30 registry populated; G3 screening completed for all 30; deeper mechanism matrix and fusion training not yet run.  
**Working branch:** `research/top30-unified-research-v01`  
**Scope:** architecture research only. G4 retrieval work remains a separate supporting workstream.

## 1. Corrected project state

The Top 30 were not screened individually after the fact. They are the leading 30 rows from the completed G3 v1.1 run over all 200 candidates (100 arch-search-v1 + 100 arch-search-v2). Each candidate was evaluated with five fixed seeds (17, 29, 43, 71, 101), five tasks, 1,000 AdamW steps, batch size 8, and 32 training plus 32 OOD examples per task. The run produced 1,000 candidate/seed reports and 5,000 candidate/seed/task observations.

- G3 workflow run: [48695126973](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48695126973)
- Summary artifact: `architecture-g3-200x5-summary`, artifact ID `16491053824`
- Source report: `ARCHITECTURE-G3-200.md`
- Machine-readable Top-30 registry: `experiments/architecture-search/top30-unified-registry-v1.json`

**What is complete:** uniform synthetic screening of all 30, as part of the 200-candidate G3 run.

**What is not complete:** per-candidate mechanism deep dives, cross-family fusion instantiation, fusion training, and independently authored Chinese/English/code/math validation. No fused Top-30 model has earned a result yet.

The Top-30 registry is checked by `scripts/validate_top30_registry.py`, with regression tests in `tests/test_top30_registry.py` and a dedicated Actions workflow for this research branch. The G4.1/G4.2 retrieval experiments centered on EPI-005 are a separate mechanism workstream. They must feed findings back into the Top-30 matrix, not replace it.

## 2. Top-30 composition and results

Family composition: 11 hierarchical_memory, 16 episodic_memory, 3 transformer.

| Rank | Candidate | Family | Macro OOD EM | Delayed retrieval | Composition | Causal | Grid | Selective unknown |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | HIE-005 | hierarchical_memory | 53.25% | 0.00% | 66.25% | 90.63% | 10.00% | 99.38% |
| 2 | V2-021 | episodic_memory | 52.75% | 0.00% | 65.63% | 88.13% | 10.63% | 99.38% |
| 3 | V2-034 | hierarchical_memory | 51.38% | 0.00% | 66.25% | 81.88% | 10.63% | 98.13% |
| 4 | V2-033 | hierarchical_memory | 51.38% | 0.00% | 66.25% | 81.88% | 10.63% | 98.13% |
| 5 | V2-025 | episodic_memory | 51.25% | 0.00% | 63.75% | 84.38% | 8.75% | 99.38% |
| 6 | EPI-004 | episodic_memory | 51.00% | 0.00% | 66.25% | 81.25% | 10.63% | 96.88% |
| 7 | EPI-005 | episodic_memory | 50.63% | 0.00% | 67.50% | 75.63% | 13.13% | 96.88% |
| 8 | V2-024 | episodic_memory | 50.63% | 0.00% | 60.00% | 78.75% | 15.00% | 99.38% |
| 9 | EPI-002 | episodic_memory | 50.63% | 0.00% | 65.63% | 81.88% | 6.25% | 99.38% |
| 10 | V2-039 | hierarchical_memory | 50.50% | 0.00% | 63.75% | 75.63% | 14.38% | 98.75% |
| 11 | V2-027 | episodic_memory | 50.13% | 0.00% | 64.38% | 75.63% | 12.50% | 98.13% |
| 12 | EPI-012 | episodic_memory | 50.00% | 0.00% | 65.63% | 75.63% | 9.38% | 99.38% |
| 13 | V2-029 | episodic_memory | 49.88% | 0.00% | 63.75% | 79.38% | 13.75% | 92.50% |
| 14 | V2-035 | hierarchical_memory | 49.63% | 0.00% | 63.75% | 75.63% | 10.63% | 98.13% |
| 15 | EPI-009 | episodic_memory | 49.63% | 0.00% | 62.50% | 81.25% | 11.88% | 92.50% |
| 16 | EPI-008 | episodic_memory | 49.50% | 0.00% | 63.75% | 75.63% | 8.75% | 99.38% |
| 17 | EPI-007 | episodic_memory | 49.38% | 0.00% | 63.75% | 75.63% | 11.88% | 95.63% |
| 18 | V2-040 | hierarchical_memory | 49.25% | 0.00% | 63.75% | 75.63% | 12.50% | 94.38% |
| 19 | V2-036 | hierarchical_memory | 49.25% | 0.00% | 63.75% | 75.63% | 9.38% | 97.50% |
| 20 | HIE-002 | hierarchical_memory | 49.13% | 0.00% | 67.50% | 75.63% | 6.25% | 96.25% |
| 21 | V2-031 | hierarchical_memory | 48.88% | 0.00% | 65.63% | 75.63% | 3.75% | 99.38% |
| 22 | V2-028 | episodic_memory | 48.63% | 0.00% | 63.75% | 75.63% | 8.13% | 95.63% |
| 23 | V2-010 | transformer | 48.63% | 0.00% | 63.75% | 81.25% | 6.88% | 91.25% |
| 24 | V2-023 | episodic_memory | 48.63% | 0.00% | 63.75% | 75.63% | 8.75% | 95.00% |
| 25 | V2-007 | transformer | 48.63% | 0.00% | 65.00% | 81.25% | 4.38% | 92.50% |
| 26 | EPI-003 | episodic_memory | 48.50% | 0.00% | 65.00% | 75.63% | 2.50% | 99.38% |
| 27 | TRA-010 | transformer | 48.50% | 0.00% | 63.75% | 78.13% | 5.63% | 95.00% |
| 28 | HIE-007 | hierarchical_memory | 48.38% | 0.00% | 66.25% | 75.63% | 4.38% | 95.63% |
| 29 | V2-022 | episodic_memory | 48.25% | 0.00% | 56.88% | 75.63% | 8.75% | 100.00% |
| 30 | HIE-009 | hierarchical_memory | 48.00% | 0.00% | 63.75% | 70.63% | 6.25% | 99.38% |

Interpretation:

1. All 30 have 0% delayed-retrieval OOD EM. This is a portfolio-wide failure signal, not a reason to discard memory architectures without further diagnostics.
2. Composition and causal intervention account for much of the strong macro score. HIE-005 leads the aggregate screen; EPI-005 is strong on composition. Those strengths are complementary hypotheses, not proof that their internal modules can already be fused.
3. Grid planning remains weak across the portfolio. V2-024 leads the Top 30 on this task at 15%, which is still low.
4. Selective-unknown is near ceiling for many candidates and is not sufficiently discriminative by itself in this protocol.
5. Macro OOD EM must not be used as the sole fusion objective.

## 3. Implementation audit: what the current modules really provide

The current `MemoryController` is a token-stream controller. It initializes memory tensors at the start of each forward call, processes input positions sequentially, and appends controller states. In the non-hierarchical key-value mode, the stored key is a learned projection of the current token/controller state. In hierarchical mode, reads combine working, episodic, and long-term token-state buffers; the hierarchical path does not currently expose a separate fact-key encoder and fact-value payload store.

Consequences:

- Current EPI/HIE modules are usable architecture baselines, but their memory is not yet a complete parsed-fact KV system.
- Setting `memory_kind=key_value` does not by itself create fact-level key/value semantics; it stores projected per-position states.
- The hierarchical controller and episodic KV controller are currently alternative controller configurations, not a fully audited dual-memory graph.
- The current autoregressive output head does not implement exact source-span pointer copying as a separately measured operation.

Therefore F1/F2 in the fusion study cannot be claimed implemented merely by combining existing family flags. They require explicit fact-slot write/read interfaces, copy-span indexing, and tests for duplicate values, unknown keys, UTF-8 offsets, and target-label isolation.

## 4. Fusion hypotheses — preserve controls and isolate one addition at a time

| Variant | Composition | Role | Gate |
|---|---|---|---|
| F0 | HIE-005-style hierarchical controller | Matched baseline | Reproduce HIE control |
| F1 | F0 + explicit episodic fact-level KV store | Memory fusion | Must improve OOD key localization without copy regression |
| F2 | F1 + source-span pointer/copy head | Retrieval/copy fusion | Must improve OOD exact copy and joint exact match |
| F3 | EPI-005-style episodic memory + smaller HIE controller | Controller-size ablation | Compare against F1 |
| F4 | F2 + compact composition/causal adapter | Reasoning fusion | Only after F2 passes |
| F5 | F2 + learned read/write/copy gate and calibrated abstention | Routing fusion | Only after F2 passes |

F0 is the control. F1 isolates fact memory. F2 isolates pointer/copy. F4/F5 are not to be mixed into the first mechanism test.

## 5. Unified experiment sequence

### Phase A — Top-30 mechanism census (all 30 remain in the same matrix)

Run every registry candidate under the same corrected fact-retrieval and planning probes, paired by seed and data manifest.

- Initial paired seeds: 17, 29, 43; expand promising or ambiguous candidates to 71 and 101.
- Include key-to-value lookup, randomized assignments, duplicate values, near-collision keys, 4/8/16/32 facts, long distractors, absent-key abstention, multi-hop retrieval, and grid planning with varied aspect ratios and shortest-path checks.
- Hold tokenizer/byte contract, trainable parameter budget, optimizer search budget, token exposure, training steps, decoding contract, and evaluation hashes constant.
- Report per-candidate parameter count, active parameters, runtime-state bytes, throughput, latency, peak memory, train/OOD metrics, seed mean/SD, and per-factor breakdown.
- Primary retrieval metrics: key localization, exact value copy, joint exact match, false-unknown and false-accept rates.
- Planning metric: environment success and path validity, not only sequence-token accuracy.

This phase is a new 30-candidate diagnostic, not a rerun of G3. The already completed G3 reports remain the historical screening baseline.

### Phase B — Fusion graph and implementation gates

1. Instantiate F0/F1/F2 with a common 129,600-parameter target and ±5% primary budget. Report runtime memory separately from trainable weights.
2. Assert exact parameter inventory against the compiler; fail closed on uncounted parameters.
3. Test causal masking, no target-value input leakage, independent fact-key and value encoding, repeated-value disambiguation, unknown-key routing, UTF-8 byte spans, and deterministic source copy.
4. Compare F0/F1/F2 with paired seeds and identical data hashes. Only then expand to F3-F5.

### Phase C — Fusion training and promotion

- Use five paired seeds for promotion.
- Primary metrics: OOD exact value copy and OOD joint exact match.
- Promote a mechanism only when the paired mean improves over F0, the improvement is repeatable on at least 4/5 seeds, and neither primary metric regresses materially.
- Keep causal/composition and planning as separate scorecards; do not hide regressions in a macro average.
- Preserve all negative results and per-seed reports.

### Phase D — External capability validation

After a mechanism passes the synthetic gate, use separately authored and held-out Chinese/English factual retrieval, paraphrases, multi-hop questions, code-symbol retrieval, mathematics facts, long-context distractors, and planning environments. The data generator and evaluation authoring process must be independent. This gate precedes any architecture promotion toward the 0.1B foundation model.

## 6. Separate workstreams and resource boundaries

- **Top-30 mainline:** the 30-candidate census and cross-family fusion above.
- **G4.2 retrieval specialist:** fact-slot KV mechanism engineering, currently centered on EPI-005. Reuse its valid utilities and split-audit ideas, but do not treat a single-candidate result as evidence about all 30.
- **Corpus/data mainline:** separate data quality, deduplication, contamination, licensing/provenance, and train/validation/test governance. The architecture benchmark does not replace corpus validation.

No merge is performed by this research branch. PR #45 remains a separate Open Draft retrieval-benchmark PR.

## 7. Completion checklist

- [x] All 30 ranked candidates registered with source metrics and factor metadata.
- [x] G3 scope and exact five-seed/five-task protocol recorded.
- [x] Completed screening distinguished from pending deep experiments and fusion.
- [x] Current memory implementation boundary documented.
- [x] Registry validator, regression tests, and research-branch workflow added.
- [ ] 30-candidate mechanism census executed with shared manifests.
- [ ] F0/F1/F2 graph compiler and instantiation tests pass.
- [ ] Paired fusion training completed and aggregated.
- [ ] External Chinese/English/code/math/planning validation completed.

## Sources inside the repository

- `docs/research/ARCHITECTURE-G3-200.md`
- `docs/research/TOP30-ARCHITECTURE-FUSION-V1.md`
- `docs/research/RETRIEVAL-DIAGNOSTIC-RESULTS-V1.md`
- `docs/research/RETRIEVAL-MECHANISM-ABLATION-V1.md`
- `src/agi_ai/architecture_modules.py`
- `scripts/run_g3_candidate.py`
