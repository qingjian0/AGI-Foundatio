# AGI-100M upstream dataset schema and license review — 2026-12-23

## Purpose and decision boundary

This supplement records an upstream-card and schema review for the 14 active sources in the pinned 2,000,000,000-byte corpus plan. It is an evidence aid for human reviewers, not a legal opinion and not a source approval.

The source-review packet still reports:
- Active sources: 14
- Approved sources: 0
- Pending decisions: 14
- Corpus plan: 2,000,000,000 target bytes, `valid_plan_pending_human_approvals`
- Approval manifest: empty

No data was acquired, staged, assembled, or trained in this review.

## Method and limitations

1. Upstream README cards were read from the exact commit revisions recorded in `corpus/source-registry-v1.json`. The revision is included in each source row below.
2. Hugging Face Dataset Viewer structure and row samples were queried on 2026-12-23. The Viewer interface used here does not accept an arbitrary historical revision, so those schemas and the first-row samples are live diagnostics, not proof of the contents of the pinned Parquet files.
3. The row probe requested at most the first 25 records for accessible sources. It is a small diagnostic sample, not a population-level license audit.
4. The FineWeb2 `multilingual_non_zh_en` selector was not available through the Viewer query. That is not evidence that the source is empty; its resolved configs and Parquet shards must be checked at the pinned revision.
5. Common Pile dataset cards explicitly warn that license laundering or inaccurate metadata can cause false-positive license labels. A row-level allowlist is necessary, but does not itself establish the underlying rights.

## Per-source evidence

| Active source | Pinned dataset revision | Viewer schema / row evidence | Review finding |
|---|---|---|---|
| `fineweb2_mandarin` | [fineweb-2 @ af9c133](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9) | Text, document identifier, URL, crawl/date and language-oriented fields; no per-record license column in the inspected schema. Config `cmn_Hani` was available in the Viewer probe. | The card advertises an ODC-By dataset/database license and references Common Crawl terms. This does not grant every crawled webpage's content rights. Retain URL, date and language; human review must address upstream site rights and attribution. |
| `fineweb2_cantonese` | [fineweb-2 @ af9c133](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9) | Same schema family; config `yue_Hani` was available in the Viewer probe. No per-record license field was exposed. | Same database-rights versus webpage-content distinction. Preserve Cantonese language identity; do not merge into Mandarin or English. |
| `fineweb2_multilingual_other` | [fineweb-2 @ af9c133](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9) | The configured multilingual selector was unavailable in the Viewer request. | Resolve the exact language-config list from the pinned repository and shard manifest. Verify that Mandarin, Cantonese and English are excluded. Viewer unavailability is not an empty-dataset result. |
| `fineweb_en` | [fineweb @ 9bb295d](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc) | Text, identifier, URL, crawl/date and dump-related fields; no per-record license field in the inspected schema. | ODC-By dataset/database terms do not independently establish rights to every source webpage. Preserve source URL and crawl provenance; keep the source pending review. |
| `fineweb_edu_en` | [fineweb-edu @ 87f0914](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) | FineWeb-style document fields plus educational filtering metadata; no per-record license field in the inspected schema. | The educational quality score is not a license. Apply the same source-page rights and attribution review as FineWeb. |
| `commonpile_stackv2_open_code` | [StackV2 @ d0e3266](https://huggingface.co/datasets/common-pile/stackv2/tree/d0e3266fce12d25de28f2576ffb7272c18b0148f) | `metadata.license` and `metadata.url` are available. A first-row sample contained a `NIST-Software` license label, which is outside the registry allowlist. | Keep the exact SPDX-style allowlist. The card says repository-level license detection may be imperfect and explicitly warns about license laundering. Reject unknown identifiers and mixed/ambiguous repository licenses. |
| `commonpile_arxiv_math_cc` | [arxiv_papers @ 963fe98](https://huggingface.co/datasets/common-pile/arxiv_papers/tree/963fe980c55b353980653f1a27c1dc0c8a2d7058) | `metadata.license` and `metadata.url` are available. Sampled rows showed mixed labels including CC-BY-4.0, CC-BY-SA-4.0, CC-BY-3.0 and generic Public Domain. | The registry allowlist of CC0-1.0 and CC-BY-4.0 is intentionally narrower than the dataset mixture. ShareAlike, older CC-BY versions, and generic Public Domain labels must not be silently upgraded. Apply the math/logic domain-evidence gate. |
| `commonpile_libretexts_math` | [libretexts_filtered @ 70388bc](https://huggingface.co/datasets/common-pile/libretexts_filtered/tree/70388bca52b4a93515e14b1d56618fd7944988fd) | `metadata.license` and `metadata.url` are available. The 25-row diagnostic sample returned CC-BY-4.0 and/or CC0 labels. | The card describes a mixed collection including permissive and ShareAlike/GFDL material. The current allowlist (Public Domain, CC0-1.0, CC-BY-4.0) should remain exact; do not admit BY-SA or GFDL. Apply the math/logic domain-evidence gate. |
| `commonpile_pubmed_scitech` | [pubmed @ 648b8cf](https://huggingface.co/datasets/common-pile/pubmed/tree/648b8cfc93953ca0663a9c96a8d842a91b98fb64) | `metadata.license` and `metadata.url` are available. The 25-row diagnostic sample returned CC-BY-4.0 and/or CC0 labels. | The upstream card describes a mixture that includes ShareAlike items as well as CC-BY/CC0. Keep only CC0-1.0 and CC-BY-4.0 at row level. Apply the science/technology domain-evidence gate. |
| `commonpile_arxiv_abstracts_scitech` | [arxiv_abstracts @ 828e35d](https://huggingface.co/datasets/common-pile/arxiv_abstracts/tree/828e35d1000f94579da8850f5f640c138279bdb5) | The schema exposes abstract/metadata and a separate `full_text_license` field. The Viewer sample showed CC0 metadata. | The pinned card states that ArXiv metadata, including abstracts, is distributed under CC0 regardless of the underlying paper's full-text license. The registry's abstract-only policy is the correct distinction: do not include full text or attachments. Apply the science/technology domain-evidence gate. |
| `commonpile_usgpo_scitech` | [usgpo @ 0b314ed](https://huggingface.co/datasets/common-pile/usgpo/tree/0b314ed37117654d04c563b7d21b6ae3445a45df) | The card describes official GovInfo documents; sampled `metadata.license` labels included generic `Public Domain`. | The card warns that license metadata can be inaccurate. The registry allows `public-domain-us`, while the normalizer deliberately maps generic `Public Domain` to `public-domain`, not `public-domain-us`. This is fail-closed behavior. Review each record's official GovInfo provenance and any third-party material before a source-specific conversion or approval. Apply the science/technology domain-evidence gate. |
| `commonpile_news_cc` | [news @ 13e76bd](https://huggingface.co/datasets/common-pile/news/tree/13e76bdc8d49ed14d710fac7e3b61186cf74c8d3) | `metadata.license` and `metadata.url` are available; the 25-row diagnostic sample showed CC-BY-4.0 labels. | Keep the CC-BY-4.0-only allowlist and require the source URL and attribution metadata. The Common Pile license-laundering warning applies; the sample does not prove every record. |
| `commonpile_library_of_congress_books` | [library_of_congress @ efa378e](https://huggingface.co/datasets/common-pile/library_of_congress/tree/efa378ea3f6feab6f64f407e7555457f0034a985) | `metadata.license` and item/source URL fields are present; the 25-row sample included generic `Public Domain` labels. | The card says the overall CC-BY-4.0 label is not a guarantee for individual records and warns of inaccurate metadata. Generic `Public Domain` does not satisfy the registry's `public-domain-us` allowlist. Require item-level Rights Advisory/rights evidence and attribution before approval. |
| `commonpile_project_gutenberg_books` | [project_gutenberg @ 01dc90a](https://huggingface.co/datasets/common-pile/project_gutenberg/tree/01dc90a5002f8977c7fb03a372c14bca29c65cf1) | README states English books marked Public Domain in provided metadata are included, plus all PG19 items described as over 100 years old. The Viewer row probe was rate-limited and no row-level sample is recorded here. | The age rule is not itself an item-level rights determination. Review each eBook's rights/header and U.S. public-domain status; do not infer `public-domain-us` solely from a generic label or the PG19 age description. The card also warns that metadata can be inaccurate. |

## Cross-cutting implementation observations

- `canonical_license` is intentionally exact: it does not infer a missing CC version and does not infer U.S. jurisdiction from generic `Public Domain`.
- The current tests explicitly assert that `Public Domain` maps to `public-domain`, while `Public Domain (US)` maps to `public-domain-us`.
- `prepare_corpus.py` checks the active source ID, valid text, minimum record size, record-license allowlist where required, and auditable domain label where required. The domain label requires a method, confidence of at least 0.8, and non-empty evidence.
- The prepare loop inspected here does not itself bind record URL hostnames to a source-specific domain allowlist. For official-source collections (USGPO, Library of Congress, Project Gutenberg, ArXiv), a URL-host/provenance check should be added at the staging audit or assembly boundary before those sources are approved.
- The approval manifest remains the final human gate. A schema match, row sample, dataset-wide license label, or record-level allowlist hit is not a substitute for the reviewer's permitted-use decision.

## Recommended follow-up hardening

1. Resolve FineWeb2 multilingual configs and the exact pinned Parquet inventory; verify language exclusions before acquiring its quota.
2. Add source-specific URL-host/provenance allowlists for official-source datasets, with adversarial host-spoofing tests.
3. Add a deterministic license-value census over the actual pinned Parquet shards (counts by canonical license, rejected/unknown labels, and source revision). A 25-row Viewer sample is not a substitute.
4. Keep all 14 decisions pending until a human reviewer records the source terms, permitted ML training use, record-level basis, reviewer identity, date, and evidence snapshot.

## Reference: upstream Common Pile license warning

The pinned Common Pile README cards repeatedly warn that license laundering and inaccurate metadata can lead to incorrectly assigned licenses. This applies even when a dataset is advertised as openly licensed and even when a row has a non-empty `metadata.license`. The row-level filters in this repository are necessary gates, not legal validation of the upstream label.
