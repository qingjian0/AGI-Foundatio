# AGI Architecture Count and Promotion Plan v1

**Date:** 2026-12-17  
**Research branch:** `research/agi-10m-1000-architecture-v2`  
**Related PR:** #47 (Draft; do not auto-merge)  
**Purpose:** Keep architecture quantity, implementation coverage, and evidence maturity separate while defining the route from low-cost screening to the AGI-100M target.

## 1. Executive decision

Keep the 1,000-entry registry as the broad design-space catalogue. Do not expand the catalogue to 5,000/10,000 until the current entries have been audited for structural uniqueness and the first matched experiments have produced useful evidence.

Use a staged funnel, but treat its counts as target capacities rather than completed results:

| Stage | Target count | Entry requirement | Exit evidence |
|---|---:|---|---|
| Catalogue | 1,000 | Unique candidate ID and explicit mechanism/factor signature | Registry integrity, family coverage, duplicate/near-duplicate audit |
| Executable shortlist | 200 | Candidate can be compiled or has a clearly specified implementation path | Exact parameter inventory, forward/backward, finite gradients |
| Matched pilot | 50 | Runnable and parameter-matched candidates | Same data hash, token budget, seeds, optimizer, and held-out splits |
| Deep evaluation | 10 | Pilot evidence is complete and reproducible | Multi-seed learning curves, task metrics, efficiency, confidence intervals |
| Scale-up finalists | 3 | Robust Pareto performance, no critical regression | Recompiled 100M implementations and matched capability evaluation |
| Main architecture | 1 | Reproducible advantage across multiple task families | Frozen architecture specification, independent rerun, documented limitations |

These are target counts, not current completion claims. The catalogue currently exists; the 200/50/10/3/1 funnel has not been completed.

## 2. Verified implementation state

The 1,000-candidate registry contains 25 families and 40 candidate specifications per family. Its provenance allocation is 600 established-architecture candidates, 200 theoretical candidates, and 200 original hypotheses.

At the current PR #47 head:

- Four candidate variants are compiled, instantiated, and runtime validated: `F10-TRF-026`, `F10-SSM-001`, `F10-RWKV-003`, and `F10-LIN-019`.
- The remaining 996 entries are schema-generated specifications, not 996 executable models.
- Three exact-10M reference models exist: R10, M10, and T10.
- Seven candidates have passed one-step trainer/optimizer/checkpoint smoke tests. Each smoke uses only four target bytes and is an engineering interface check.
- The default formal pilot is seven candidates × three seeds × 262,144 target bytes = 5,505,024 target bytes. Formal matched-budget training runs remain zero.
- The 2B-byte corpus is a target plan, not a collected corpus. Fourteen source allocations are active; source approvals, staged shards, and assembled bytes remain zero.

Latest verified CI on commit `66273ebdbae5da09bc707e04a84819730f44829c`:
- Architecture prototype validation run 50057845425: success.
- Foundation validation run 50057845432: success.

## 3. Keep distinct research tracks separate

The repository contains multiple related but non-equivalent tracks. Their evidence must not be pooled into one architecture leaderboard without a declared protocol bridge.

### A. 1,000-candidate / 10M compiler track

This track validates registry integrity, family contracts, candidate compilers, and the shared byte-language-model training adapter. Current runtime coverage is four candidates, not 1,000.

### B. 200-candidate G3 / Top-30 track

The historical G3 screen covered 200 candidates with five seeds and five synthetic tasks; the Top-30 finalist registry and implementation census are separate downstream artifacts. The Top-30 retrieval matrix completed 30/30 jobs, but its postmortem reports very weak answerable OOD exact match (best Assignment 2.78%, Key 1.39%, Format 2.78%). This is a failed promotion gate, not a winner ranking.

### C. 129,600-parameter Foundation track

The exact 129,600-parameter work is a separate small-model cognitive/memory research track. Its parameter target and benchmark evidence must not be conflated with the 10M reference models or the eventual 100M base model.

## 4. Architecture-family allocation

Keep 25 families × 40 candidate specifications for catalogue balance, but rank families by implementation readiness and expected information gain rather than by catalogue size.

Prioritize implementation coverage in this order:

1. Transformer and attention references.
2. State-space and recurrent sequence models.
3. Hybrid attention/SSM/recurrent models.
4. Linear attention and gated memory-update models.
5. Explicit, episodic, and hierarchical memory mechanisms.
6. Original cognitive-control and modular architectures.

For every candidate, record:
- family and candidate ID;
- mechanism-level description (not just hyperparameter values);
- trainable parameter count and formula;
- persistent/runtime state size;
- supported sequence and streaming semantics;
- unsupported factor combinations;
- compiler/runtime/test status;
- matched-training status;
- benchmark protocol and evidence links.

A change only to width, depth, head count, or a scalar hyperparameter is a configuration variant, not automatically a new architecture family or structurally independent candidate.

## 5. Correct scale-up route to AGI-100M

The 10M prototypes are low-cost architecture references. They are not 100M models and their raw ranking must not be assumed to survive scale-up.

For each finalist:

1. Freeze its mechanism and factor choices at 10M.
2. Re-solve dimensions for the 100M parameter budget; do not multiply every width by ten.
3. Recompute parameter formulas and compare them with the instantiated trainable tensor inventory.
4. Re-audit activation memory, recurrent/cache state, sequence-length behavior, and inference throughput.
5. Train each 100M finalist on the same approved corpus, tokenizer, token budget, seeds, optimizer, and held-out splits.
6. Re-run language modeling and capability tasks separately: delayed retrieval, compositional generalization, causal intervention, planning, selective abstention, error correction, and cross-task transfer.
7. Select by multi-objective Pareto evidence; do not collapse all capabilities into a single synthetic score without publishing the component metrics.

The 100M main architecture is selected only after the 100M implementations themselves pass these gates.

## 6. Promotion and rejection rules

A candidate cannot be promoted based on:
- registry presence;
- a family name or literature association;
- one successful forward pass;
- one optimizer step;
- training-set fit alone;
- synthetic benchmark score without held-out controls;
- throughput measured on a single short, uncontrolled CPU run.

A candidate can advance only when its implementation, exact parameter inventory, data manifest, seed-level reports, held-out results, and resource measurements are reproducible.

Report both raw results and uncertainty. Include parameter count, training tokens, wall time, peak memory, inference throughput, per-task metrics, and negative controls.

## 7. Immediate execution queue

1. Preserve PR #47 and its green CI; do not duplicate compiler/runtime work.
2. Download and archive the latest stage-1/factor-grid CI artifact; extract its machine-readable candidate audit.
3. Run the corpus source-approval and staged-sample QA process against the 14 active allocations.
4. Once approved shards exist, run the staging audit and assemble the corpus only after all source-level checks pass.
5. Execute the seven-candidate × three-seed × 262,144-byte pilot under the existing matched-training protocol.
6. Aggregate seed-level validation/test loss, bits-per-byte, throughput, and memory; retain all per-run manifests.
7. Use the pilot to select the next 50-candidate implementation/evaluation batch; do not infer a winner from smoke tests.
8. Create the first 100M recompiled finalist matrix only after the low-cost screen has yielded reproducible finalists.

## 8. Current decision

**Catalogue size: retain 1,000.**  
**Executable coverage: expand from 4, with family-level implementation batches.**  
**Formal training: blocked at the corpus approval/staging gate.**  
**100M winner: not selected.**

This document is a planning and evidence-accounting artifact. It does not claim that the 200/50/10/3/1 funnel, corpus acquisition, matched training, or 100M scale-up has already happened.
