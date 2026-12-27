# AGI-100M 2B token quota-gap snapshot (2026-12-14)

## Provenance

This report is derived from the integrated acquisition artifact created by GitHub Actions run **49121354289**, head `4442a871c9b4de` (full SHA recorded in the machine-readable plan), artifact ID `16680290683`. The project SentencePiece tokenizer SHA-256 is `f3634fe460d204d679d5d5365df94c7e99137d5a6b90a05b0bf30ba20dc9668f`. Actual counts include one EOS token per document and remove exact duplicates within the acquisition snapshot.

The total in this report is **1,207,648,609 tokens**, equal to 60.3824% of the 2B target. This is still an acquisition snapshot, not the combined re-curated corpus: the merged legacy + latest snapshot workflow is separately running exact/near deduplication and privacy filtering. All source rights remain pending.

## Category gaps

| Category | Target | Actual | Additional needed | Above quota |
|---|---:|---:|---:|---:|
| zh-general | 640,000,000 | 79,813,135 | 560,186,865 | 0 |
| en-general | 360,000,000 | 108,544,337 | 251,455,663 | 0 |
| math-logic | 200,000,000 | 531,128,879 | 0 | 331,128,879 |
| code | 240,000,000 | 153,993,689 | 86,006,311 | 0 |
| science-tech | 200,000,000 | 49,143,730 | 150,856,270 | 0 |
| books-encyclopedia | 160,000,000 | 90,232,437 | 69,767,563 | 0 |
| education-tutorials | 100,000,000 | 104,882,957 | 0 | 4,882,957 |
| other-languages | 100,000,000 | 89,909,445 | 10,090,555 | 0 |
| **Total** | **2,000,000,000** | **1,207,648,609** | **1,128,363,227** | **336,011,836** |

Because math-logic and education-tutorials are above their assigned category budgets, the sum of deficits (1,128,363,227) exceeds the net growth to the overall total (792,351,391). These excess tokens must be downsampled to quota after the combined global dedup and source review; excess in one category does not compensate for a shortfall in another category.

## Work plan implied by the data

1. Prioritize net-new Chinese general text; it is short by 560.19M tokens.
2. Grow English general by 251.46M and science-tech by 150.86M.
3. Grow code by 86.01M, books by 69.77M and other languages by 10.09M.
4. Keep math-logic at or below 200M and education at or below 100M in the final mix.
5. Recompute all gaps after merged legacy + latest curation, global exact/near dedup, category-label audit and SentencePiece recount.

## Limits

The labels are acquisition categories, not human-confirmed semantic labels. All sources remain `pending`; this arithmetic plan does not approve data for training, does not validate privacy/quality/contamination and does not select training documents.
