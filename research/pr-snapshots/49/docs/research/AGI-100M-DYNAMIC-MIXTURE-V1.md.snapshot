# AGI-100M Dynamic Data Mixture V1 — 2026-12-16

## Decision

Keep the pinned 2B-token eight-category quota as the corpus accounting baseline. Do not treat it as the proven optimal training mixture. Separate (1) corpus eligibility and release quotas from (2) training-time sampling weights. Implement a bounded, evidence-driven dynamic mixture only after a rights-verified, privacy-reviewed, deduplicated train pool exists.

This design combines:
- DoReMi-style domain-level robust reweighting as a diagnostic baseline.
- RegMix-style proxy-mixture search for candidate schedules.
- RegMix-D-style use of proxy loss trajectories to produce stage-specific weights.
- Hard corpus quotas and source-lineage constraints from this repository.

External evidence:
- DoReMi, NeurIPS 2023: https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html
- RegMix, ICLR 2025: https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html
- RegMix-D, Findings of AACL 2026: https://aclanthology.org/2026.findings-aacl.84/

These papers establish useful methods, not that their reported gains transfer to this 97.632M-parameter project.

## 1. Frozen accounting baseline

Target total: 2,000,000,000 project SentencePiece tokens, including the project's documented EOS accounting.

| Category | Target share | Target tokens |
|---|---:|---:|
| zh-general | 32% | 640M |
| en-general | 18% | 360M |
| math-logic | 10% | 200M |
| code | 12% | 240M |
| science-tech | 10% | 200M |
| books-encyclopedia | 8% | 160M |
| education-tutorials | 5% | 100M |
| other-languages | 5% | 100M |
| **Total** | **100%** | **2,000M** |

Latest completed 11-shard snapshot (Actions run 49206377731; artifact 16714964372): 1,207,648,609 tokens. The quota arithmetic is:
- Under-quota categories require 1,128,363,227 additional tokens before downsampling.
- Existing above-quota tokens total 336,011,836 (math 331,128,879; education 4,882,957).
- Net growth after quota-aware downsampling is 792,351,391 tokens.

The 2B targets are planning caps and an accounting baseline. They are not evidence that these are optimal training-time proportions.

## 2. Separate the four data dimensions

Never collapse these into one label:
1. Primary content category: one exclusive accounting bucket for quota arithmetic.
2. Language: multi-label or segment-level attribution; multilingual documents must not be double-counted.
3. Source lineage: publisher, dataset, config, revision, upstream component and document identifiers.
4. Quality/eligibility: human-audited quality, privacy state, rights state, contamination state and split.

A document may be Chinese-language science content from a composite web source. It must have one quota bucket, while retaining all other dimensions as metadata.

## 3. Candidate-source intake order

Use only fixed-revision, traceable candidate samples. No candidate is automatically cleared by public visibility or repository SPDX metadata.

Priority for controlled sampling after source review:
1. FineWeb2-HQ cmn_Hani and ChineseWebText2.0-HighQuality as separate Chinese candidates. Retain lineage fields; do not combine before cross-source exact/near dedup. FineWeb2-HQ is a subset of FineWeb2 and is not additive with it.
2. Scientific Papers papers-3 as a separate English-science candidate, retaining DOI, paper ID, authors, venue and year; article-level rights and benchmark-contamination review remain required.
3. FineWeb2 cmn_Hani as a raw-scale/control sample, excluding its test split and deduplicating against FineWeb2-HQ.
4. Ultra-FineWeb only as source-stratified diagnostics; preserve its component source field and exclude blocked components.
5. OpenCSG Fineweb-Edu Chinese V2.1, SkyPile-150B and HPLT3.0 remain outside training acquisition until custom/community or underlying-content terms are resolved.

The 2026-12-14 source review is the provenance record: docs/research/AGI-100M-HF-SOURCE-REVIEW-2026-12-14.md.

## 4. Dynamic quota-aware acquisition

For each category i, compute eligible net-new tokens from actual document-level selection, not source-reported token claims:

eligible_i = train_split_tokens_after_exact_dedup_near_dedup_privacy_and_rights_gates

remaining_i = max(0, target_i - eligible_i)

A source contributes to eligible_i only when:
- source revision and source-to-document mapping are recorded;
- the applicable data and underlying-content rights review is complete;
- privacy screening and required quarantine review are complete;
- project-tokenizer counts are measured;
- exact and near-duplicate checks run against the existing pool and all current candidates;
- the record is assigned to train only after document/source-family split isolation.

Acquisition priority is based on remaining quota, estimated net-new yield after overlap, audited quality and collection cost. Rights-pending sources are not assigned a positive training-eligible yield; they stay in a separate candidate queue.

Do not collect additional math-logic or education tokens while their eligible pools exceed their target caps. Keep existing excess in the raw archive, but exclude it from the quota-capped train selection unless a later controlled experiment explicitly changes the cap.

## 5. Dynamic training-mixture experiment

### Stage A — engineering pilot

Run the existing 10M-token GPU pilot only to measure throughput, peak memory, checkpoint size, tokenizer throughput, data-loader stalls and restart correctness. It is not a mixture-quality experiment and cannot select mixture weights.

### Stage B — proxy mixture search

After a release-eligible corpus candidate exists:
- Build a small proxy model and use the exact same tokenizer, document splits and filtering rules as the target candidate.
- Compare a fixed 8-category baseline, a DoReMi-style robust reweighting baseline, and a small set of RegMix-inspired sampled mixtures.
- Start with 8–12 candidate mixtures, 2 seeds for screening, and a fixed proxy-token budget per candidate. Expand only the leading candidates to 3 seeds.
- Log per-domain validation loss trajectories, not just endpoint loss. Keep validation documents separate from training and never use the locked test split to update weights.
- Evaluate Chinese, English, code, math, science and general-language validation separately, plus the project's held-out cognitive/task suite.

This is a deliberately smaller project-scale experiment than the 512-proxy RegMix paper. Its transfer to the 97.632M target must be measured, not assumed.

### Stage C — bounded dynamic schedule

Generate an offline schedule from the proxy trajectories. For the 2B-token target run:
- Divide training into 20 equal 100M-token windows.
- Recompute candidate weights only at window boundaries.
- Smooth weights across adjacent windows; do not react to one noisy validation measurement.
- Keep each category within a pre-registered floor and ceiling around the accounting baseline. Initial experimental bounds: 0.75x–1.25x baseline share, renormalized across categories; no category can be driven to zero.
- Preserve a static-mixture control with the same total token budget, same corpus snapshot, same tokenizer and same training compute.
- Freeze the schedule and its manifest before the final target run; do not tune on test results.

If a category lacks enough eligible documents to meet its scheduled draw, record a quota shortfall and redistribute only under the pre-registered rule. Never silently substitute unreviewed data.

## 6. Evaluation and acceptance

A dynamic schedule is accepted only if:
- all source and document manifests resolve to immutable revisions and hashes;
- train/validation/test and source-family boundaries are disjoint;
- category and language counts reconcile without multilingual double-counting;
- the schedule sums exactly to the target token budget;
- each category remains inside its registered bounds;
- the dynamic run beats or matches the static control on the pre-registered aggregate validation objective across 3 seeds, without a material regression in any protected domain;
- confidence intervals and per-domain results are reported;
- the final test set is evaluated once after schedule freeze.

A lower aggregate validation loss alone is insufficient if it hides a large regression in Chinese, code, math or science.

## 7. Current blockers and exact next actions

1. Human annotation is still blank in the 600-document audit package from run 49210339107. Generate annotation metrics only after the labels are completed.
2. The six-source Chinese/science candidate pilot run 49210339119 was cancelled; do not count it as successful acquisition.
3. No source in the 2026-12-14 review is promoted to the formal mixture; rights review remains a separate gate.
4. The completed Foundation validation run 49210339234 proves engineering smoke and tests, not corpus release readiness or full pretraining.
5. Next implementation increment: add a report-only dynamic-mixture planner that consumes the acquired-mixture audit plus source eligibility and category validation metrics, emits bounded per-window weights and a deterministic manifest, and refuses to emit a trainable selection when any release gate is unresolved.

## Status

- Accounting baseline: defined.
- Existing acquisition snapshot: measured, not released.
- Human audit: sample package exists; annotation pending.
- Candidate source review: documented; no source promoted.
- Dynamic schedule: bounded report-only planner implemented; proxy evidence and release gates pending.
- Formal pretraining: not established by current evidence.


## 8. Planner implementation — 2026-12-16

Implemented in `scripts/build_dynamic_mixture_schedule.py` with regression tests in `tests/test_build_dynamic_mixture_schedule.py`.

Input contract:
- `baseline_shares`: exact category map summing to 1.0.
- `release_gates`: all six booleans must be true: source rights, privacy review, human quality review, deduplication, benchmark-contamination review and split isolation.
- `windows`: ordered proxy windows, each containing `validation_loss_by_seed`, a mapping from at least three immutable seed IDs to complete positive finite category-loss maps.
- `seed_count` must equal the number of supplied seed trajectories; it is no longer accepted as metadata without the underlying per-seed evidence.
- Category losses are aggregated by geometric mean across seeds before calculating weights; both aggregate and per-seed losses are retained in the output.
- `corpus_snapshot_id` and `proxy_experiment_id` are required non-empty immutable identifiers; `tokens_per_window` is optional.

Default planner:
- Temperature 0.20 on centered log validation loss.
- Exponential multiplier around the baseline, clipped to 0.75x–1.25x.
- Adjacent-window EMA smoothing 0.50.
- Deterministic bounded-simplex projection.
- Largest-remainder integer token allocation per window.
- SHA-256 over the canonical JSON manifest.

CLI:
`python scripts/build_dynamic_mixture_schedule.py --input proxy-mixture-input.json --output dynamic-mixture-schedule.json`

The six release gates intentionally block schedule emission until the candidate pool has passed the stated corpus review. The planner does not itself verify those reviews; it requires their explicit upstream result. The schedule is report-only and is not a document selector.

Tests cover deterministic output, exact per-window budget conservation, baseline-relative bounds, loss-responsive weights, unresolved-gate rejection, missing-domain rejection, non-finite loss rejection, missing seed trajectories and geometric aggregation. Input structure is specified in `schemas/agi100m-dynamic-mixture-input.schema.json`; `examples/agi100m-dynamic-mixture-input.template.json` is intentionally blocked (all release gates false and no proxy windows).

## Updated implementation status

- Dynamic-mixture research protocol: documented.
- Report-only planner: implemented on the research branch.
- Planner regression tests: added; latest Foundation CI is running on PR #30 head `9ad0e0eeb3f1a9b1b4b8ef7680d6a2208f7e41a4`.
- Multi-seed contract: implemented; per-window loss evidence must include at least three actual seed trajectories.
- Input JSON Schema and a deliberately blocked template: added for reproducible handoff.
- Proxy validation trajectories: not yet available.
- Human annotation and source-rights promotion: still pending.
- Dynamic-versus-static three-seed comparison: not run.
- Formal corpus release and full pretraining: not established.
