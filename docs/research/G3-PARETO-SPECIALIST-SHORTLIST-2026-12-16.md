# G3 Pareto Recovery and Task-Specialist Shortlist — 2026-12-16

**Status:** evidence audit and next-experiment selection. This document does not promote an architecture.
**Source:** G3 v1.1, 200 candidates × 5 seeds × 5 synthetic tasks; source artifact \`architecture-g3-200x5-summary\` (workflow run \`48695126973\`, artifact \`16491053824\`).

## 1. Decision

Do not treat the macro-ranked Top 30 as the complete architecture shortlist.

The G3 report contains 32 Pareto-front candidates, but only 7 are also in the macro-ranked Top 30. Therefore 25 Pareto candidates are outside the Top 30. A macro-only cut discards trade-off-optimal candidates, including fast Transformers, dynamic-compute models, retrieval-augmented models, and specialized recurrent systems.

The next comparison should use:
1. HIE-005 as the macro-leading reference;
2. EPI-005 / V2-024 as episodic-memory retrieval comparators;
3. a small Transformer control (TRA-010 / V2-006);
4. task-specialist probes for composition, causal intervention, grid planning, and selective unknown.

This is a measurement shortlist, not a final Top 10 and not an AGI ranking.

## 2. What G3 actually measured

- 200/200 candidates completed.
- 1,000 candidate-seed reports across five seeds (17, 29, 43, 71, 101).
- Five synthetic OOD tasks: delayed retrieval, compositional rules, causal intervention, grid planning, selective unknown.
- HIE-005 led the five-task macro at 53.25%.
- All 200 candidates scored 0% on delayed-retrieval OOD exact match.
- Best grid-planning result in the full portfolio was HYB-005 at 18.125%; the highest macro candidate is not the best planner.
- Selective-unknown leaders reached 100%, but that does not compensate for zero delayed-retrieval transfer.

The benchmark is an architecture-screening diagnostic. It does not measure Chinese/English language modeling, code generation, mathematical reasoning, or broad general intelligence.

## 3. Pareto-front coverage

The complete G3 Pareto front contains 32 candidates; the macro Top 30 contains only 7 of them.

| Family | Pareto candidates |
|---|---|
| Hierarchical memory | HIE-005, HIE-002, V2-031, V2-037, V2-038 |
| Episodic memory | V2-024, EPI-008 |
| Transformer | V2-010, TRA-010, V2-006, V2-008, V2-005, V2-002, TRA-005, TRA-015 |
| Dynamic compute | V2-073, DYN-007, DYN-008, DYN-001 |
| Recurrent | REC-011, V2-020, REC-003, REC-006 |
| Retrieval augmented | V2-049, V2-047, V2-046, V2-050, V2-042 |
| Mixture of experts | MIX-005, MIX-001, V2-086, V2-083 |

The Pareto set should remain intact in the registry. It should not be overwritten by a new macro-only rank.

## 4. Task-specific evidence

### Composition

The highest mean OOD exact match is 72.50%, shared by V2-050, V2-049, V2-046, V2-044, V2-047, and V2-001.

Among these, V2-049, V2-047, V2-046, and V2-050 are Pareto-front candidates. Their reported OOD latency is approximately 3.6–5.7 ms. They are useful specialist probes, not general winners.

### Causal intervention

- DYN-008: 91.875%.
- V2-073: 90.625%.
- HIE-005: 90.625%.
- V2-021: 88.125%.

DYN-008 and V2-073 preserve a dynamic-compute alternative to HIE. The results justify a matched comparison, not an assumption that dynamic compute is universally better.

### Grid planning

- HYB-005: 18.125%.
- V2-076: 17.50%.
- V2-074: 17.50%.
- HYB-002: 17.50%.
- V2-078: 16.875%.
- TRA-011: 16.25%.

These scores remain low. Keep HYB-005 and fast dynamic-compute candidates as planning diagnostics, but do not add a large planner module to the foundation model before the task and symbolic baseline are improved.

### Selective unknown

V2-020 and REC-006 are Pareto-front candidates with 100% OOD exact match on this task. Several other recurrent candidates also reach 100%. Retain V2-020 and REC-006 as the compact recurrent comparison pair.

### Delayed retrieval

Every one of the 200 candidates scored 0%. This is the main unresolved capability failure. No architecture should be promoted on the basis of strong scores in the other four tasks while this task remains unsolved.

## 5. Retrieval evidence from the separate Top-30 V1 matrix

The completed retrieval matrix used 30 candidates, three seeds (17, 29, 43), and 400 training steps per seed. It is a separate protocol from G3.

The aggregate report shows very weak exact-match transfer:
- Best Assignment OOD: HIE-007, 2.78%.
- Best Key OOD: HIE-005, 1.39%.
- Best Format OOD: EPI-007, 2.78%.
- Best Unknown OOD: TRA-010, 63.89%.

HIE-005's macro lead does not transfer to uniformly strong retrieval behavior. The Top-30 retrieval aggregate is diagnostic evidence only; it does not establish natural-language retrieval.

## 6. Focused shortlist for the next controlled experiments

| Role | Candidates | Why retain |
|---|---|---|
| Macro reference | HIE-005 | Highest G3 five-task macro |
| Episodic-memory comparison | EPI-005, V2-024, EPI-008 | Separate family/memory design; V2-024 and EPI-008 are Pareto |
| Fast Transformer control | TRA-010, V2-006, V2-010 | Different latency/parameter trade-offs; V2-006 is Pareto outside macro Top 30 |
| Causal specialist | DYN-008, V2-073 | High causal OOD scores; both on Pareto front |
| Composition specialist | V2-049, V2-047, V2-046 | High composition score and Pareto coverage |
| Planning diagnostic | HYB-005, V2-076, V2-074 | Best/near-best grid scores; no promotion implied |
| Unknown specialist | V2-020, REC-006 | Pareto candidates at 100% selective-unknown |

This is intentionally a role-based roster. For a small first comparison, use HIE-005, EPI-005, TRA-010, DYN-008, V2-049, HYB-005, and V2-020. Add the remaining specialists only after the benchmark contract is stable.

## 7. Current execution status and next gates

- Top-30 registry validation previously passed.
- Top-30 implementation census previously passed 30/30 candidate instantiation and forward smoke, with exact parameter inventory.
- F0/F1/F2 component budget audit passed: F0 132,848 parameters; F1/F2 126,978, all within the 129,600 ±5% band.
- F1/F2 have not earned end-to-end training or promotion.
- The V2 factor-isolated retrieval benchmark and its aggregation tests are implemented. Previous pilot attempts were cancelled at the 60-minute workflow limit before producing a three-seed report.
- On 2026-12-16, the V2 runner was updated to batch autoregressive generation and validation-margin scoring; the workflow timeout was raised to 120 minutes. A strict parity test was added to compare batched outputs/NLL with the original single-example path. The NLL parity test exposed sequence-length-dependent behavior; the implementation now groups equal-length inputs. The latest run must pass before the HIE-005 three-seed experiment is considered launched.
- The HIE-005 three-seed pilot is a benchmark baseline only. A good HIE-005 result does not promote HIE-005 or validate F0/F1/F2.

### Ordered gates

1. Pass the batched-vs-single parity tests for HIE, EPI, and Transformer representatives.
2. Complete HIE-005 seeds 17/29/43 with artifacts and paired bootstrap report.
3. Run matched EPI-005 and TRA-010 baselines on the same manifests and budgets.
4. Run the focused task-specialist comparison on the tasks each candidate was selected to probe.
5. Only then test matched F0/F1/F2 and any compact HIE/EPI fusion.
6. Validate a passed mechanism on independently authored Chinese/English retrieval, code, mathematics, and multi-hop tasks.

## 8. Promotion criteria

No candidate is promoted unless:
- all candidates share the same seed-specific manifest hashes, data exposure, optimizer, and evaluation protocol;
- the task-specific metric improves over the relevant baseline in paired comparisons;
- gains reproduce across seeds with uncertainty intervals;
- the architecture does not obtain its headline score by collapsing another required capability;
- parameter count, active parameters, memory, throughput, and latency are reported separately;
- natural-language transfer is independently measured before foundation-model selection.

**Current decision:** no final architecture winner; retain the full 32-member Pareto set, use the role-based shortlist above, and prioritize the delayed-retrieval failure.
