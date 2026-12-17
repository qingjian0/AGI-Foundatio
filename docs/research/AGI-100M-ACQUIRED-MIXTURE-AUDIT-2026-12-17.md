# AGI-100M acquired mixture audit: verified snapshot 2026-12-17

## Executive status

- Source acquisition run: `49860814531`
- Source artifact: `17030259275` (`agi-100m-mixture-expansion-v1`)
- Source artifact digest: `sha256:c731557993b77aec911f75f720dcadfc5a7e905372a8828a5dc478561dfaa89f`
- Audit workflow run: `49963422562`
- Audit artifact: `17074293204` (`agi-100m-acquired-mixture-human-audit-v1`)
- Audit artifact digest: `sha256:7cd9bca4260ae09ce01d540c9ff991b764ab2de8df3c52b11aeede4cbe8d33e0`
- The audit pack is bound to the exact acquisition run and artifact above.
- Audit status is `sample_manifest_only_pending_human_review`. This is not a rights approval, quality approval, or training release.

## Verified corpus arithmetic

The acquisition artifact's `expansion-audit.json` reports **1,207,648,609 tokens** against a 2,000,000,000-token target: **60.3824% coverage**. It reports 846,685 unique documents after removing 10,463 exact duplicates.

| Category | Actual tokens | Target tokens | Gap to target | Coverage |
|---|---:|---:|---:|---:|
| Chinese general | 79,813,135 | 640,000,000 | 560,186,865 | 12.47% |
| English general | 108,544,337 | 360,000,000 | 251,455,663 | 30.15% |
| Science & technology | 49,143,730 | 200,000,000 | 150,856,270 | 24.57% |
| Code | 153,993,689 | 240,000,000 | 86,006,311 | 64.16% |
| Books & encyclopedia | 90,232,437 | 160,000,000 | 69,767,563 | 56.40% |
| Other languages | 89,909,445 | 100,000,000 | 10,090,555 | 89.91% |
| Education & tutorials | 104,882,957 | 100,000,000 | 0 (4,882,957 above quota) | 104.88% |
| Math & logic | 531,128,879 | 200,000,000 | 0 (331,128,879 above quota) | 265.56% |

The arithmetic rebalance plan reports:
- 1,128,363,227 additional tokens needed before downsampling over-quota categories.
- 336,011,836 tokens above category quotas.
- 792,351,391 net growth to reach the 2B total after quota rebalance.

The largest deficits are Chinese general, English general, and science/technology. Math/logic is heavily over quota and should not receive additional acquisition priority under this target mix. Education is slightly over quota.

## Dynamic sampling proposal

The supplied dynamic-mixture plan is a **planning-only** middle-phase proposal, with no quality or validation feedback supplied (both factors are neutral). Its weights are:

| Category | Dynamic weight |
|---|---:|
| Chinese general | 35.4714% |
| English general | 19.3829% |
| Science & technology | 10.8721% |
| Books & encyclopedia | 8.1696% |
| Code | 12.0196% |
| Math & logic | 5.5378% |
| Education & tutorials | 3.9839% |
| Other languages | 4.5627% |

These are provisional sampling weights, not measured optimal training proportions. The dynamic plan explicitly keeps source-rights and human-audit gates unchanged.

## Human audit sample status

- 600 records sampled deterministically from 846,685 documents.
- 12 category × source × config strata, capped at 50 samples per stratum.
- Sampling seed: `20261212`.
- Deduplication: NFKC normalization plus collapsed Unicode whitespace; 10,463 duplicate documents removed.
- Annotation fields are present but blank: `audited_category`, `audited_source_relevance`, `audited_language`, `audited_quality`, `audit_notes`.
- All five represented source families have license-review status `pending`: Wikimedia Wikipedia, Dolma 3.5 Pool, Orca Math, ML-ArXiv Papers, and the scientific-paper dataset.

The sample manifest is ready for annotation, but **zero human labels are present in this artifact**. Do not calculate classifier precision/recall or approve corpus release from this sample until annotation is completed and reviewed.

## Acquisition and release gates

1. Prioritize acquisition against the measured deficits: Chinese general first, then English general and science/technology; continue code/books according to quality and verified source availability.
2. Stop adding math/logic and education until category rebalance has been applied and reviewed.
3. Annotate the 600-record stratified sample; calculate weighted category/source relevance, language, and quality metrics with uncertainty intervals.
4. Complete source-by-source license, terms, attribution, and underlying-content review. Current statuses are all pending.
5. Re-run deduplication, contamination screening, and category accounting on the frozen candidate release; verify exact tokenizer and artifact hashes.
6. Only then freeze a training corpus and authorize a measured pretraining pilot.

## Interpretation limits

The artifact is provenance-bound to the latest acquisition workflow, but its reported corpus total is still 1.2076B tokens, not 2B. The word “2B” denotes the target budget, not the amount acquired. This audit pack does not establish corpus quality, licensing clearance, benchmark cleanliness, or model-training readiness.
