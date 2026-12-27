# AGI-100M Chinese and science candidate pilot — measured sample (2026-12-14)

## Snapshot and method

The candidate pilot from workflow run **49123874420** produced five successful pinned source shards and one missing source (`TiWu-Lab/CC-zh` was interrupted by a runner shutdown). The new partial-aware summarizer is designed to preserve successful shards and report missing source names rather than discard the audit sample.

The five available JSONL files contain **42,000 raw records**. After full-text exact deduplication using Unicode NFKC + collapsed whitespace + SHA-256, **41,837 unique documents** remain; 163 repeated records are removed. The fixed project SentencePiece tokenizer (`f3634fe4…9668f`) counts **52,967,194 raw tokens including EOS**, or **52,199,827 tokens after global exact deduplication**.

| Source shard | Raw docs | Unique docs | Unique tokens after global dedup | Key result |
|---|---:|---:|---:|---|
| ChineseWebText2.0-HQ | 10,000 | 9,992 | 7,891,172 | Quality mean 0.96277; toxicity mean 0.0002846 |
| FineWeb2 `cmn_Hani` | 10,000 | 10,000 | 11,917,116 | No project quality-score field; language-score filter >=0.90 |
| FineWeb2-HQ `cmn_Hani` | 10,000 | 10,000 | 11,030,820 | Requested 12 columns only; 768-d embedding column excluded |
| Ultra-FineWeb `zh` | 10,000 | 10,000 | 11,788,222 | All 8 source components retained |
| Scientific Papers-3 | 2,000 | 1,846 | 9,572,497 | 154 exact repeated full texts within this 2k sample |
| **Total** | **42,000** | **41,837** | **52,199,827** | **163 exact duplicate rows removed** |

The only cross-source exact duplicate found in these five samples was one row shared between ChineseWebText2.0-HQ and Ultra-FineWeb. This does not estimate overlap in the full datasets.

## Score and source diagnostics

ChineseWebText2.0-HQ's sampled quality scores have mean 0.96277, median 0.97357, p10 0.91758 and p90 0.98877. Sampled toxicity score mean is 0.0002846, p99 0.0054319. The high model scores are useful filtering metadata, not human quality labels.

FineWeb2-HQ's quality-score values are not calibrated probabilities: sample mean 0.08447, median 0.01624, with a wide distribution (p10 0.00437, p90 0.23622). The selected source retains its classifier score and original crawl metadata.

Ultra-FineWeb's score mean is 0.73266, median 0.7167; its 10,000 sample rows retain the component mix: Tele 6,276; CCI3 1,611; ChineseWebText 688; SkyPile 646; WanJuan 468; IndustryCorpus 246; WuDao 64; MiChao 1. The source-level rights matrix remains pending.

Scientific Papers-3 has mean text length 17,541.7 characters and median 16,025; its 2,000-row sample contains 1,846 unique full texts. The repository card declares CC-BY-4.0, but article-level provenance and rights remain pending.

## Sample file integrity

All file hashes below are over the exact JSONL outputs produced by the candidate collection jobs.

| File | Bytes | SHA-256 |
|---|---:|---|
| `chineseweb2-highquality.jsonl` | 36,264,161 | `8973d9ccedbb2de4a09726b7d31cbbd9ad7cf47770638c98dfc1a74af68521b8` |
| `fineweb2-cmn.jsonl` | 52,798,607 | `7f3dd504bb50dc60836fd15d5257db77b2d91f15ca9199417c2e29b475d98f63` |
| `fineweb2-hq-cmn.jsonl` | 51,588,513 | `d055081e70a128780f3d782ce6caa016146382861ef9aeed94f1986877ce905c` |
| `ultrafineweb-zh.jsonl` | 47,620,432 | `9487415b7e4439d3af424e89846eba5fa0ffb3a1a6172865ad160213841e3eb9` |
| `scientific-papers-3.jsonl` | 37,178,134 | `161ca79249935c09277eb965b6dde17ad026a51b8916c57a54af002ec79339ca` |

## Decision

These samples are useful for source comparison and further human auditing. They are not complete inventories, not representative quality estimates and not rights-cleared training data. Keep every source pending until component-level rights, privacy, category quality, benchmark contamination and full-corpus dedup are complete. Do not add the 52.20M sample tokens to the formal 2B budget.
