# AGI-100M Hugging Face source review — 2026-12-14

## Decision summary

The Chinese candidate shortlist now contains live Hub snapshots and README-level license evidence. Public visibility and a repository SPDX tag are not treated as sufficient source-rights clearance. No candidate in this review is promoted into the formal 2B-token training mixture.

For the next controlled sampling round, prioritize FineWeb2-HQ cmn_Hani and ChineseWebText2.0-HighQuality as separate quality-filtered candidates, then compare them with a smaller raw FineWeb2 cmn_Hani scale control. Their lineage overlaps and they must not be added together before document-level exact/near dedup and provenance reconciliation.

Keep Ultra-FineWeb as a component-attributed composite candidate, not a single cleared source. Keep OpenCSG Fineweb-Edu Chinese V2.1, SkyPile-150B, and HPLT3.0 out of acquisition until their custom or underlying-content terms are resolved. Keep scientific-papers papers-3 as an English science candidate requiring article-level source-rights review.

## Live repository evidence

All revisions, metadata labels, visibility, gating, storage, and last-modified dates below were checked through Hugging Face repository metadata and file listings on 2026-12-14. Sizes are repository bytes, not project tokens.

| Candidate | Revision | Repository evidence | Data scope | Metadata license | Current gate |
|---|---|---|---|---|---|
| FineWeb2 cmn_Hani | af9c13333eb981300149d5ca60a8e9d659b276b9 | Public, ungated; cmn_Hani/train 1,621,984,299,196 bytes; test 86,798,945 bytes | 636,058,984 train docs; test 33,296 docs; 12 metadata/text fields | ODC-BY | Pending ODC attribution/upstream provenance review, privacy and project quality sample |
| FineWeb2-HQ cmn_Hani | c0c06e94fd3a44ae9e802b2b0fc533817601eb5e | Public, ungated; 841,317,541,508 Parquet bytes | 54,211,986 train docs; claimed top 10% of parent per language; includes 768-d embeddings | ODC-BY | Pending rights, PII and project sample audit; a subset of FineWeb2, not additive |
| ChineseWebText2.0-HighQuality | 8007a3ed1f6b9351f82afb2643f8bb6ff094b029 | Public, ungated; 279,149,487,345 bytes | 155,493,566 train docs; fields text, domain, toxicity, quality_score | Apache-2.0 metadata | Pending proof that derived distribution is covered by upstream grant; no dedup has been applied |
| Ultra-FineWeb zh | 02c85641e3d19a854be2e09139c25adaa9518063 | Public, ungated; zh folder 324,321,485,291 bytes | 131,006,462 rows; fields content, score, source; eight named source components | Apache-2.0 repository metadata | Pending component-by-component upstream rights, access-gate and overlap reconciliation |
| Fineweb-Edu-Chinese V2.1 | a5b574efa48beb3a8f6887ef0b093becf004328b | Public, ungated; 2,416,187,195,398 repository bytes; score folders present | Score 4–5: 17,790,513 lines; 3–4: 289,975,835; 2–3: 649,842,063 | Apache-2.0 metadata | Pending OpenCSG Community License and explicit permission review; token scale claims unresolved |
| SkyPile-150B | d6395caa3005bcbf21dd80585c15f60004f77ccb | Public, ungated; 1,313,260,699,778 bytes | Publisher claims 150B tokens and 233M unique pages | No simple SPDX metadata; README references Skywork Community License and Apache-2.0 | Pending custom-license and residual-sensitive-data review |
| HPLT3.0 | 3394d6ba8dae4da834e3b11771daf95028a960b1 | Public HF metadata; usedStorage=0; README says data is not hosted on HF | cmn_Hans: 2.213B docs / 2.972T Gemma-3 vocabulary tokens; external NIRD maps | CC0-1.0 metadata for packaging | Pending underlying webpage rights, PII and provenance review; CC0 is not a grant for extracted page text |
| Scientific Papers papers-3 | 2afbff4d28c3a8d5ebb30e881c75208e6c8c7cbc | Public, ungated; repo storage 7.65TB across releases | papers-3: about 27.4M papers / 198GB; fields retain paper ID, DOI, authors, venue and full text | CC-BY-4.0 repository metadata | Pending article-level source rights, provenance and benchmark-contamination review |

## Important corrections and caveats

### 1. OpenCSG Fineweb-Edu Chinese V2.1

The Hub frontmatter labels the repository apache-2.0, and the repository is publicly readable. The README, however, says use requires the OpenCSG Community License, refers to Apache-2.0 as an additional condition, requests permission for commercial use, and asks users to contact the publisher. The README also says to await the open-source release although the public repo currently exposes all three score directories. Record this as a custom-license / public-availability ambiguity, not as Apache-cleared training data.

Live folder sizes are:
- 4_5: 74,294,352,764 bytes.
- 3_4: 857,414,736,818 bytes.
- 2_3: 1,484,434,090,427 bytes.

The README's English token claims are 46B / 530B / 930B, while its Chinese text says 46亿 / 530亿 / 930亿 (4.6B / 53B / 93B). A publisher response in discussion #4 states that the token figures use Qwen2Tokenizer and extrapolate from the average of 10,000 random rows. Another discussion participant reported a score-4–5 count of 28B, but that independent count has not been reproduced. All token fields are therefore set to null in the machine-readable candidate registry; source token claims are preserved separately as conflicting claims. None is an AGI-100M SentencePiece count.

The first controlled slice should be 4_5 only after the license/permission question is resolved. The project must count the raw text using its pinned SentencePiece tokenizer.

### 2. FineWeb2 and FineWeb2-HQ

FineWeb2's cmn_Hani training folder is about 1.622TB and its test folder about 86.8MB. Keep the test split out of training. The dataset card gives word/document/byte counts rather than a project-specific model token count, and the sample showed mixed-quality web content including advertisements and SEO/noisy page concatenations.

FineWeb2-HQ is a model-selected top-10% subset of FineWeb2, with a much larger Parquet payload partly due to an embeddings column. It is not a second independent source. The initial pilot should use Parquet projection to keep text, identifiers, URL/date/dump/source fields and quality/language/minhash metadata while excluding the 768-dimensional embeddings. Model quality scores are ranking signals, not human annotations.

### 3. ChineseWebText2.0-HighQuality

The README reports 155,493,566 rows and declares Apache-2.0, with quality_score >= 0.9 and toxicity.score <= 0.01. The card states this derived release has not been deduplicated or rewritten and is independent of the official CASIA-LM maintainers. Treat the upstream CASIA attribution and grant as a separate review item; sample by domain and quality band and run cross-source dedup before counting net-new tokens.

### 4. Ultra-FineWeb and SkyPile

Ultra-FineWeb exposes the source column, which must be retained. Its eight source components include gated sources and sources with unknown or subset-specific terms. Repository Apache-2.0 does not clear every underlying component. Do not count the composite additively with its component sources.

SkyPile is public and ungated but carries a Skywork Community License in addition to the Apache reference in its README. Its data card acknowledges residual emails, phone numbers and IP addresses. Keep it outside acquisition until the actual community-license conditions and privacy sample are reviewed.

### 5. HPLT3.0 and scientific papers

HPLT's HF repository is metadata and documentation only; its files are hosted on the HPLT NIRD data lake. CC0 applies to the packaging, not a blanket grant over Internet Archive/Common Crawl webpage contents. The existing WDS10 Chinese pilot plan selects one shard with an MD5 checksum but remains planned_not_downloaded.

The scientific-papers papers-3 subset is useful for the 200M science-tech token budget and retains strong bibliographic provenance fields. Repository-level CC-BY-4.0 metadata does not establish rights for each underlying article. Preserve identifiers and review article-level sources; check contamination against evaluation benchmarks before any training selection.

## Recommended controlled sampling order

1. Sample FineWeb2-HQ cmn_Hani and ChineseWebText2.0-HighQuality separately, retaining all metadata and a fixed revision. Do not combine them before lineage overlap analysis.
2. Use raw FineWeb2 cmn_Hani as a scale/control sample only after the same privacy/domain filtering. Exclude its test split.
3. Sample Ultra-FineWeb zh only as a source-stratified diagnostic. Emit counts and quality summaries by each of the eight source values and keep blocked components excluded from the eligible pool.
4. Keep OpenCSG and SkyPile as rights-pending candidates; do not acquire into the training mixture until the actual community license/permission conditions are recorded.
5. Download only the checksum-pinned HPLT WDS10 shard after the underlying-content review; keep cmn_Hans and cmn_Hant separate.
6. Keep papers-3 as a separate English-science candidate and retain paper_id, DOI, authors, year, venue and article-level source data.

For every candidate, the next report must give (a) raw record count, (b) project SentencePiece token count, (c) exact duplicates removed, (d) near-duplicate overlap against current snapshots and all other candidates, (e) domain/source/language breakdown, (f) privacy quarantine count, and (g) rights-review state. Only the deduplicated, rights-verified, privacy-reviewed train-only selection may enter a release candidate.

## Live references

- FineWeb2: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
- FineWeb2-HQ: https://huggingface.co/datasets/epfml/FineWeb2-HQ
- ChineseWebText2.0-HighQuality: https://huggingface.co/datasets/Morton-Li/ChineseWebText2.0-HighQuality
- Ultra-FineWeb: https://huggingface.co/datasets/openbmb/Ultra-FineWeb
- Fineweb-Edu-Chinese V2.1: https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1
- OpenCSG token-count discussion #4: https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/discussions/4
- SkyPile-150B: https://huggingface.co/datasets/Skywork/SkyPile-150B
- HPLT3.0: https://huggingface.co/datasets/HPLT/HPLT3.0
- Scientific Papers: https://huggingface.co/datasets/scientifi-papers/scientific-papers
