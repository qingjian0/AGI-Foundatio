# AGI-100M 来源审核工作包 v1

**状态：** 未审核；按仓库来源注册表和配额表整理。本文件不构成许可判定或审批。

## 审核规则

- 核对 pinned revision 对应的官方 dataset card、license/terms 与内容来源。Hub 标签或 public 状态不代表批准。
- record_license_required=true 时，核对记录级许可、来源 URL/作者/仓库信息和筛选字段；缺失、未知或不在 allowlist 的记录按现有 pipeline 规则排除。
- 人工审核须填写来源 ID、唯一 approval ID、审核人、ISO 日期、许可依据、允许用途和决策依据。未审保持 pending。
- 每项核对用途限制、署名/相同方式共享义务、排除项、留存条件、必需字段、语言/领域过滤及可复核证据链接。
- 不能核实的项目记为 deferred/rejected；不得推定批准。

## 活动来源总表

| Source ID | Dataset / config | Revision | 类别 | 配额 bytes | 注册表许可状态（待核） | 记录级许可 | 审核 |
|---|---|---|---|---:|---|---|---|
| fineweb2_mandarin | HuggingFaceFW/fineweb-2 / cmn_Hani / train | af9c13333eb981300149d5ca60a8e9d659b276b9 | chinese | 550000000 | dataset_level_odc_by_upstream_review_required (odc-by) | not flagged | pending |
| fineweb2_cantonese | HuggingFaceFW/fineweb-2 / yue_Hani / train | af9c13333eb981300149d5ca60a8e9d659b276b9 | chinese | 150000000 | dataset_level_odc_by_upstream_review_required (odc-by) | not flagged | pending |
| fineweb_edu_en | HuggingFaceFW/fineweb-edu / default / train | 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 | english | 250000000 | dataset_level_odc_by_upstream_review_required (odc-by) | not flagged | pending |
| fineweb_en | HuggingFaceFW/fineweb / default / train | 9bb295ddab0e05d785b879661af7260fed5140fc | english | 150000000 | dataset_level_odc_by_upstream_review_required (odc-by) | not flagged | pending |
| commonpile_stackv2_open_code | common-pile/stackv2 / default / train | d0e3266fce12d25de28f2576ffb7272c18b0148f | code | 300000000 | per_record_license_required (per_document) | required | pending |
| commonpile_arxiv_math_cc | common-pile/arxiv_papers / default / train | 963fe980c55b353980653f1a27c1dc0c8a2d7058 | math_logic | 160000000 | per_record_license_required (per_document) | required | pending |
| commonpile_libretexts_math | common-pile/libretexts_filtered / default / train | 70388bca52b4a93515e14b1d56618fd7944988fd | math_logic | 40000000 | per_record_license_required (per_document) | required | pending |
| commonpile_pubmed_scitech | common-pile/pubmed / default / train | 648b8cfc93953ca0663a9c96a8d842a91b98fb64 | science_technology | 120000000 | per_record_license_required (per_document) | required | pending |
| commonpile_arxiv_abstracts_scitech | common-pile/arxiv_abstracts / default / train | 828e35d1000f94579da8850f5f640c138279bdb5 | science_technology | 40000000 | dataset_metadata_cc0_abstracts_only (cc0-1.0) | not flagged | pending |
| commonpile_usgpo_scitech | common-pile/usgpo / default / train | 0b314ed37117654d04c563b7d21b6ae3445a45df | science_technology | 40000000 | record_provenance_review_required (public_sector_source_mixed) | required | pending |
| commonpile_news_cc | common-pile/news / default / train | 13e76bdc8d49ed14d710fac7e3b61186cf74c8d3 | general_web | 100000000 | per_record_license_required (per_document) | required | pending |
| commonpile_library_of_congress_books | common-pile/library_of_congress / default / train | efa378ea3f6feab6f64f407e7555457f0034a985 | books_encyclopedia | 40000000 | dataset_license_cc_by4_per_record_review_required (cc-by-4.0) | required | pending |
| commonpile_project_gutenberg_books | common-pile/project_gutenberg / default / train | 01dc90a5002f8977c7fb03a372c14bca29c65cf1 | books_encyclopedia | 20000000 | per_record_public_domain_required (per_document) | required | pending |
| fineweb2_multilingual_other | HuggingFaceFW/fineweb-2 / multilingual_non_zh_en / train | af9c13333eb981300149d5ca60a8e9d659b276b9 | other | 40000000 | dataset_level_odc_by_upstream_review_required (odc-by) | not flagged | pending |

## fineweb2_mandarin

- Dataset: HuggingFaceFW/fineweb-2
- Config / split / revision: cmn_Hani / train / af9c13333eb981300149d5ca60a8e9d659b276b9
- Category / quota: chinese / 550000000 UTF-8 bytes
- Registry license metadata (not approval): dataset_level_odc_by_upstream_review_required; odc-by
- Record-level license required: false
- Allowed values in current registry: none listed
- Required fields: text, id, url, language
- Required domain label: not specified
- Registry note: FineWeb2 Mandarin Chinese config (cmn_Hani, verified in the pinned upstream dataset card). It does not distinguish Simplified from Traditional script; preserve URL and language metadata.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## fineweb2_cantonese

- Dataset: HuggingFaceFW/fineweb-2
- Config / split / revision: yue_Hani / train / af9c13333eb981300149d5ca60a8e9d659b276b9
- Category / quota: chinese / 150000000 UTF-8 bytes
- Registry license metadata (not approval): dataset_level_odc_by_upstream_review_required; odc-by
- Record-level license required: false
- Allowed values in current registry: none listed
- Required fields: text, id, url, language
- Required domain label: not specified
- Registry note: FineWeb2 Cantonese config (yue_Hani, verified in the pinned upstream dataset card); classified as Chinese language data, not mislabeled as Traditional Mandarin.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## fineweb_edu_en

- Dataset: HuggingFaceFW/fineweb-edu
- Config / split / revision: default / train / 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
- Category / quota: english / 250000000 UTF-8 bytes
- Registry license metadata (not approval): dataset_level_odc_by_upstream_review_required; odc-by
- Record-level license required: false
- Allowed values in current registry: none listed
- Required fields: text, id, url, language, score
- Required domain label: not specified
- Registry note: English educational web subset; dataset is ODC-BY, but retain original URL and source metadata because underlying webpage rights are not replaced by the dataset metadata.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## fineweb_en

- Dataset: HuggingFaceFW/fineweb
- Config / split / revision: default / train / 9bb295ddab0e05d785b879661af7260fed5140fc
- Category / quota: english / 150000000 UTF-8 bytes
- Registry license metadata (not approval): dataset_level_odc_by_upstream_review_required; odc-by
- Record-level license required: false
- Allowed values in current registry: none listed
- Required fields: text, id, url, language
- Required domain label: not specified
- Registry note: FineWeb English web corpus; default config verified in the pinned upstream dataset card. Preserve URL and language metadata.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## commonpile_stackv2_open_code

- Dataset: common-pile/stackv2
- Config / split / revision: default / train / d0e3266fce12d25de28f2576ffb7272c18b0148f
- Category / quota: code / 300000000 UTF-8 bytes
- Registry license metadata (not approval): per_record_license_required; per_document
- Record-level license required: true
- Allowed values in current registry: mit, apache-2.0, bsd-2-clause, bsd-3-clause, isc, cc0-1.0, cc-by-4.0, zlib
- Required fields: text, id, metadata.license, metadata.url
- Required domain label: not specified
- Registry note: Use Common Pile's openly licensed Stack V2 subset, not raw The Stack V2. Keep source URL, repository/revision metadata and detected licenses. Only the explicit allowlist is accepted automatically; all other records are rejected pending manual review.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## commonpile_arxiv_math_cc

- Dataset: common-pile/arxiv_papers
- Config / split / revision: default / train / 963fe980c55b353980653f1a27c1dc0c8a2d7058
- Category / quota: math_logic / 160000000 UTF-8 bytes
- Registry license metadata (not approval): per_record_license_required; per_document
- Record-level license required: true
- Allowed values in current registry: cc0-1.0, cc-by-4.0
- Required fields: text, id, metadata.license, metadata.url
- Required domain label: math_logic
- Registry note: Route only records classified as mathematics/logic by the pinned domain-label export stage. CC-BY-SA and other license variants are excluded from the automatic allowlist.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## commonpile_libretexts_math

- Dataset: common-pile/libretexts_filtered
- Config / split / revision: default / train / 70388bca52b4a93515e14b1d56618fd7944988fd
- Category / quota: math_logic / 40000000 UTF-8 bytes
- Registry license metadata (not approval): per_record_license_required; per_document
- Record-level license required: true
- Allowed values in current registry: public-domain, cc0-1.0, cc-by-4.0
- Required fields: text, id, metadata.license, metadata.url
- Required domain label: math_logic
- Registry note: Filter sections to math/logic using a pinned domain-label stage. GFDL and CC-BY-SA records are kept out of the automatic allowlist; preserve book URL and title.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## commonpile_pubmed_scitech

- Dataset: common-pile/pubmed
- Config / split / revision: default / train / 648b8cfc93953ca0663a9c96a8d842a91b98fb64
- Category / quota: science_technology / 120000000 UTF-8 bytes
- Registry license metadata (not approval): per_record_license_required; per_document
- Record-level license required: true
- Allowed values in current registry: cc0-1.0, cc-by-4.0
- Required fields: text, id, metadata.license, metadata.url
- Required domain label: science_technology
- Registry note: Use only biomedical/science articles with explicit CC0 or CC-BY-4.0 metadata; other variants are rejected pending manual review.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## commonpile_arxiv_abstracts_scitech

- Dataset: common-pile/arxiv_abstracts
- Config / split / revision: default / train / 828e35d1000f94579da8850f5f640c138279bdb5
- Category / quota: science_technology / 40000000 UTF-8 bytes
- Registry license metadata (not approval): dataset_metadata_cc0_abstracts_only; cc0-1.0
- Record-level license required: false
- Allowed values in current registry: none listed
- Required fields: text, id
- Required domain label: science_technology
- Registry note: Abstract metadata only; do not substitute full paper text or infer license for attached full text.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## commonpile_usgpo_scitech

- Dataset: common-pile/usgpo
- Config / split / revision: default / train / 0b314ed37117654d04c563b7d21b6ae3445a45df
- Category / quota: science_technology / 40000000 UTF-8 bytes
- Registry license metadata (not approval): record_provenance_review_required; public_sector_source_mixed
- Record-level license required: true
- Allowed values in current registry: public-domain-us
- Required fields: text, id, metadata
- Required domain label: science_technology
- Registry note: Government-authored works are often public domain, but the source card notes possible record-level licensing/provenance issues. Require explicit public-domain-US attribution or manual approval; reject third-party material.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## commonpile_news_cc

- Dataset: common-pile/news
- Config / split / revision: default / train / 13e76bdc8d49ed14d710fac7e3b61186cf74c8d3
- Category / quota: general_web / 100000000 UTF-8 bytes
- Registry license metadata (not approval): per_record_license_required; per_document
- Record-level license required: true
- Allowed values in current registry: cc-by-4.0
- Required fields: text, id, metadata.license, metadata.url
- Required domain label: not specified
- Registry note: News sources are described as CC-BY/CC-BY-SA; only CC-BY-4.0 is automatic. Preserve article URL/byline; share-alike records need separate review.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## commonpile_library_of_congress_books

- Dataset: common-pile/library_of_congress
- Config / split / revision: default / train / efa378ea3f6feab6f64f407e7555457f0034a985
- Category / quota: books_encyclopedia / 40000000 UTF-8 bytes
- Registry license metadata (not approval): dataset_license_cc_by4_per_record_review_required; cc-by-4.0
- Record-level license required: true
- Allowed values in current registry: public-domain-us, cc-by-4.0
- Required fields: text, id, metadata.license, metadata.url
- Required domain label: not specified
- Registry note: Dataset card states overall CC-BY-4.0 but explicitly warns that this is not a guarantee for every document. Preserve per-document source and license metadata.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## commonpile_project_gutenberg_books

- Dataset: common-pile/project_gutenberg
- Config / split / revision: default / train / 01dc90a5002f8977c7fb03a372c14bca29c65cf1
- Category / quota: books_encyclopedia / 20000000 UTF-8 bytes
- Registry license metadata (not approval): per_record_public_domain_required; per_document
- Record-level license required: true
- Allowed values in current registry: public-domain-us
- Required fields: text, id, metadata
- Required domain label: not specified
- Registry note: Only English works explicitly marked public domain in the supplied source metadata. Preserve title and original work/source identifiers.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## fineweb2_multilingual_other

- Dataset: HuggingFaceFW/fineweb-2
- Config / split / revision: multilingual_non_zh_en / train / af9c13333eb981300149d5ca60a8e9d659b276b9
- Category / quota: other / 40000000 UTF-8 bytes
- Registry license metadata (not approval): dataset_level_odc_by_upstream_review_required; odc-by
- Record-level license required: false
- Allowed values in current registry: none listed
- Required fields: text, id, url, language
- Required domain label: not specified
- Registry note: FineWeb2 multilingual long-tail selector excluding Mandarin (cmn), Cantonese (yue), and English (eng) configs; exporter resolves the selector against the pinned dataset config list.

### Human review fields

- Decision: pending / approved / rejected / deferred
- Approval ID, reviewer, reviewed_at: {{fill after review}}
- Official dataset card URL and pinned revision evidence: {{fill}}
- License/terms URL and exact relevant clause: {{fill}}
- Content and record-level license evidence: {{fill}}
- Permitted training use and restrictions: {{fill}}
- Attribution/share-alike/notice obligations: {{fill}}
- Required-field and sample audit evidence: {{fill}}
- Exclusions, unresolved questions, decision rationale: {{fill}}
- Evidence snapshot date and immutable artifact hash: {{fill}}

## Non-active sources: reserve or quarantine, excluded from this mixture

| Source ID | State | Registry note |
|---|---|---|
| `fineweb2_multilingual_wikipedia_reserve` | reserve_only | CC-BY-SA/GFDL attribution and share-alike need a separate written review. |
| `gair_mathpile_commercial_reserve` | reserve_only | Gated dataset; access was not granted to the connected account. |
| `openwebmath_quarantine` | quarantined | Explicit license metadata is missing in the inspected source record. |
| `codeparrot_github_code_clean_quarantine` | quarantined | A dataset-level Apache tag does not establish one license for upstream code. |

These four entries are outside the active 2B-byte mixture and must not enter ingestion through this review packet.

## Completion criteria

- 14 active sources have individual review records; current mixture totals 2,000,000,000 UTF-8 bytes.
- Only sources explicitly approved and satisfying record-level filtering enter the approved manifest.
- After approval, pin and collect exact revision/config; filter records, deduplicate globally, meet quotas, split, screen contamination, and hash the release.
- Existing trainer requires the full 2B-byte / 14-source release. This packet does not change that contract or create a small pilot path.

## Current status

- Registry has 18 candidate sources; 14 are active in the mixture.
- approvals-v1.json contains 0 approved sources.
- No formal corpus release; no formal 100M pretraining run.

Source IDs, quota, revision, config and registry notes are copied from corpus/source-registry-v1.json and corpus/mixture-v1.json. Registry notes are review inputs, not human approval.