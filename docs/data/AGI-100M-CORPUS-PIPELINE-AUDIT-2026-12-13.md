# AGI-100M Corpus Pipeline — Corrected Status Audit (2026-12-13)

## Scope and correction

This document supersedes the earlier narrow audit based only on commit `b55d16d`. The active research branch `research/agi-100m-from-scratch-v1` contains a much larger body of corpus engineering: the branch comparison against the early acquisition commit reports 551 commits ahead and 1 behind. The earlier 10M-token pilot is not the current corpus ceiling.

Do not add the two large corpus snapshots below together. They are distinct artifacts with different source inventories, processing runs, and token distributions.

## Snapshot A — curated training candidate

Source workflow: [48709244802](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48709244802)

Artifacts:
- `agi-100m-curated-candidate-v1`, ID `16493425651`, 2,061,282,550 bytes, SHA-256 `98c879e7de3755c3403c77a6f1bd15b62bf406084a32a65653b9296dc370106b`.
- `agi-100m-audit-pack-v1`, ID `16492756772`, 3,601,369 bytes, SHA-256 `6829ddab6b2e00e00892a3f84e7168bcec5578e269dc06ea92e486d80cce803b`.

Measured results:
- Raw records: 1,886,760.
- Privacy-quarantined: 34,156.
- Records entering deduplication: 1,852,604.
- Exact duplicates removed: 174,612.
- Near duplicates removed: 96,582.
- Length-filtered: 42,374.
- Encoding-filtered: 776.
- Retained: 1,538,260 documents.
- Actual SentencePiece tokens including per-document EOS: 1,561,960,999.
- Train: 1,530,582,625; validation: 15,457,773; test: 15,920,601.
- Tokenizer SHA-256: `f3634fe460d204d679d5d5365df94c7e99137d5a6b90a05b0bf30ba20dc9668f`.

Token distribution:
- Language: English 78.85%, Chinese 16.10%, mixed Chinese/English 4.95%, other/mixed below 0.1%.
- Category: math/logic 27.03%, Chinese general 20.93%, English general 18.05%, code 14.60%, books 7.27%, education 4.56%, other languages 4.21%, science/technology 3.35%.
- Source concentration: Dolma 3.5 Pool 66.55%, Wikimedia 28.20%, three other sources 5.25% combined.

The candidate is provisional, not release-ready.

## Snapshot B — eight-category acquisition expansion

Source workflow: [48792598391](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48792598391)

All 12 collection jobs (including category top-ups) and the assembly job completed successfully.

- Artifact `agi-100m-mixture-expansion-v1`, ID `16527101645`.
- Size: 1,505,036,431 bytes.
- SHA-256: `c0c481cd89c2e0e0280f843556f884e4b9003056c5e3bd2bfc0dd2e98b73adca`.
- Unique documents: 848,835.
- Actual tokens: 1,211,916,495.
- Exact duplicates removed: 10,463.
- Cross-category exact duplicates removed: 0.
- Artifact expiry: 2026-12-25T13:42:51Z.

Actual category tokens vs the current 2B-token planning quotas:

| Category | Actual tokens | Target tokens | Deficit | Excess |
|---|---:|---:|---:|---:|
| zh-general | 79,813,135 | 640,000,000 | 560,186,865 | 0 |
| en-general | 108,544,337 | 360,000,000 | 251,455,663 | 0 |
| math-logic | 534,713,359 | 200,000,000 | 0 | 334,713,359 |
| code | 154,677,095 | 240,000,000 | 85,322,905 | 0 |
| science-tech | 49,143,730 | 200,000,000 | 150,856,270 | 0 |
| books-encyclopedia | 90,232,437 | 160,000,000 | 69,767,563 | 0 |
| education-tutorials | 104,882,957 | 100,000,000 | 0 | 4,882,957 |
| other-languages | 89,909,445 | 100,000,000 | 10,090,555 | 0 |
| **Total** | **1,211,916,495** | **2,000,000,000** | **1,127,679,821** | **339,596,316** |

Net growth to reach 2B after quota-capping overrepresented categories is 788,083,505 tokens. These calculations depend on predicted category labels and are planning arithmetic, not proof of semantic category correctness.

## Human audit — latest actual state

Workflow: [49058005068](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49058005068), conclusion success.

Artifact:
- `agi-100m-acquired-mixture-human-audit-v1`, ID `16651764467`.
- SHA-256: `263a81486537ac4af9c3796aa849b43461f79700c8bc7eef30caf10128d5858a`.
- 600 sampled records, 12 category × source × config strata, 50 per stratum.
- Population represented: 848,835 unique documents.
- Five sources appear; every source remains `license_review_status=pending`.

The artifact ZIP was downloaded and inspected directly. All 600 rows have blank values for:
- `audited_category`
- `audited_source_relevance`
- `audited_language`
- `audited_quality`

Therefore the sampling workflow succeeded, but human annotation and weighted evaluation have not yet happened.

### Initial sample spot-check findings (not population estimates)

A direct sample inspection found examples requiring particular attention:
- `en-general / cc_all_dressed`: SEO/portfolio-directory style text.
- `education-tutorials / common_pile_textbook`: some sampled text resembles fragmented botanical reference material rather than a tutorial.
- `math-logic / swallow-math`: a sampled document discusses biorhythm pseudoscience.
- `other-languages / hplt`: a sampled item is English-language baseball content.
- `science-tech`: the two source strata contain scientific paper material, but source rights still need review.
- `code / swallow-code`: sampled text appears to be code/documentation.
- `zh-general`: short and long entries coexist; language and category should be confirmed from the actual body.

These are examples from a stratified sample, not a measured error rate. They justify completing the 600 labels before using category labels for hard quota cuts.

## Existing pipeline capabilities already present

The repository already contains mature implementations; do not recreate them:
- `scripts/filter_split_corpus.py`: filtering, privacy handling, exact/near deduplication and deterministic document splits.
- `scripts/train_tokenizer.py`: train-only SentencePiece fitting with UTF-8-byte-bounded long-document chunking.
- `scripts/count_corpus_tokens.py`: actual token counting.
- `scripts/audit_acquired_mixture.py` and `scripts/evaluate_acquired_mixture_audit.py`: stratified human audit and weighted metrics.
- `scripts/plan_mixture_rebalance.py`: target quotas and disk-backed deterministic whole-document selection.
- `scripts/encode_corpus.py` and `scripts/pretrain_lm100m.py`: disk-backed int32 token encoding and mapped-token pretraining.
- `scripts/validate_source_registry.py` and `scripts/validate_corpus_release.py`: source registry and frozen release checks.

The 2026-12-12/13 mixture plan already specifies deterministic, train-only, whole-document quota selection through a disk-backed SQLite external sort. A real full-corpus document selection manifest has not yet been evidenced.

## Release blockers

1. Human annotation of the 600-row acquired-mixture sample and weighted category/language/quality/source-relevance metrics.
2. Source/config-level rights review. The five source entries in Snapshot A and all five sources in Snapshot B remain pending; a Hub database license tag is not a substitute for underlying content rights and attribution review.
3. Privacy quarantine triage. The regex screen covers email/private IP/credential patterns but does not comprehensively detect names, postal addresses or phone numbers.
4. Benchmark contamination. The earlier synthetic-only screen run `48736569096` failed before scanning because it expected root-level split paths. The current workflow uses file discovery to locate nested split files; the latest default source run was updated to `48709244802`, but a successful rerun and report have not yet been verified. External benchmark contamination remains a separate task.
5. Human validation of category labels before deterministic quota selection.
6. Recompute final token counts, split hashes, tokenizer hash and release manifest after any data removals or relabeling.

## Next execution order

### D1 — Complete the 600-row human audit
- Fill all four annotation fields independently of predicted labels.
- Use `uncertain` where a label cannot be assigned.
- Run `scripts/evaluate_acquired_mixture_audit.py`.
- Publish weighted confusion matrix, per-class precision/recall/F1, macro-F1, coverage and source-level summaries.

### D2 — Resolve source/config rights and privacy
- Review each source/config and its upstream content chain.
- Record actual license URL, terms URL, attribution requirements, reviewer and review date.
- Triage quarantined rows; preserve quarantine provenance.
- Exclude unresolved sources from any release-ready subset.

### D3 — Correct category mapping and rebalance
- Use human-audit metrics to revise category labels/source mappings.
- Re-run acquisition audit and compute quotas from corrected labels.
- Use the existing SQLite-backed whole-document selector; do not edit source shards.
- Recompute selected manifest and achieved token proportions.

### D4 — Contamination and release freeze
- Rerun the synthetic contamination screen against the correct nested split path.
- Add external benchmark suites and report exact/near-match findings separately.
- Validate source registry, split hashes, tokenizer hashes, document boundaries and token counts.
- Only then create a release-ready corpus manifest.

### D5 — Training handoff
- Preserve the existing tokenizer and encoding pipeline.
- Run the 10M-token GPU systems pilot only on a frozen, approved manifest.
- Track validation loss and bits-per-byte; keep data quality and model capability claims separate.

## Current completion classification

- 10.08M bilingual pilot: completed.
- 1.562B-token curated candidate: built and artifact inspected; provisional.
- 1.212B-token eight-category expansion: acquired and audited; provisional.
- 600-row human audit package: generated and artifact inspected; 0/600 annotated.
- Weighted human evaluation: outstanding.
- Source rights and privacy disposition: outstanding.
- Synthetic contamination screen: latest successful run not evidenced.
- Full 2B-token quota-balanced release corpus: not completed.
- Frozen training release and AGI-100M pretraining handoff: not completed.

## Configuration consistency correction

The base YAML previously carried an older six-way `initial_mixture` (35% zh, 25% en, 15% code, 10% math, 10% science, 5% other), while the versioned eight-category mixture JSON defines the current 2B-token planning baseline (32/18/10/12/10/8/5/5). The pretraining runner does not currently load this YAML directly, but leaving two conflicting defaults creates avoidable ambiguity.

The base YAML now points to `configs/mixture/agi-100m-v1.json` as the sole category-mixture source of truth. Its status remains candidate-only pending human category audit and source review. Language shares remain an orthogonal metadata dimension and are not added to category shares.
