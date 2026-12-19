# FineWeb family source evidence snapshot v1

Checked: 2026-12-20
Scope: upstream dataset-card statements and linked license/terms for the five active FineWeb-family allocations in the pinned AGI corpus plan. This is a source-evidence snapshot, not an approval or legal determination.

## Pinned source mapping

| AGI source ID | Upstream dataset revision | Config | Pinned dataset card |
|---|---|---|---|
| fineweb2_mandarin | HuggingFaceFW/fineweb-2@af9c13333eb981300149d5ca60a8e9d659b276b9 | cmn_Hani | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/af9c13333eb981300149d5ca60a8e9d659b276b9/README.md |
| fineweb2_cantonese | HuggingFaceFW/fineweb-2@af9c13333eb981300149d5ca60a8e9d659b276b9 | yue_Hani | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/af9c13333eb981300149d5ca60a8e9d659b276b9/README.md |
| fineweb2_multilingual_other | HuggingFaceFW/fineweb-2@af9c13333eb981300149d5ca60a8e9d659b276b9 | multilingual_non_zh_en | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/af9c13333eb981300149d5ca60a8e9d659b276b9/README.md |
| fineweb_en | HuggingFaceFW/fineweb@9bb295ddab0e05d785b879661af7260fed5140fc | default | https://huggingface.co/datasets/HuggingFaceFW/fineweb/blob/9bb295ddab0e05d785b879661af7260fed5140fc/README.md |
| fineweb_edu_en | HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 | default | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/README.md |

The revision values and source IDs above match `corpus/source-review-decisions-v1.json` in this branch at the time of capture.

## Statements observed in the upstream cards

- FineWeb2 describes its data as sourced from Common Crawl snapshots and states that the dataset is released under ODC-By 1.0; its card also says use is subject to Common Crawl Terms of Use.
- FineWeb describes English web data processed from Common Crawl and states ODC-By 1.0; its card also points to Common Crawl Terms of Use.
- FineWeb-Edu describes an educational subset of web data and labels the dataset ODC-By 1.0.
- These are upstream dataset-level statements. The cards do not establish the license of every original web page.

## Linked terms and unresolved scope

- ODC-By 1.0: https://opendatacommons.org/licenses/by/1-0/
  - The license text says it governs rights over the database, not the individual contents; other rights may require separate clearance.
- Common Crawl Terms of Use: https://commoncrawl.org/terms-of-use
  - The terms say crawled content may be subject to separate terms from the owners of that content.
- FineWeb / FineWeb2 cards point users to Common Crawl terms. These upstream statements do not establish that the original page owner licensed each included document for this project's intended use, nor define an attribution method for the planned corpus/model release.

## Review disposition

All five AGI source decisions remain `pending`. Do not infer per-document clearance or approve the source solely from the dataset-level ODC-By label. A human review must decide the attribution and content-rights treatment and record its rationale in the source review packet. Any retained corpus rows must preserve source URL and provenance fields required by the registry.
