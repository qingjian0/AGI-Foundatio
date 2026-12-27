# Chinese scientific corpus candidate: CSL — 2026-12-18

## Finding

Add `neuclir/csl` as a focused Chinese science-tech pilot candidate. The pinned Hugging Face dataset revision is `69d5404fa1bb6baa80d59af2869748e05c60f8df`. Its card declares Apache-2.0 and reports 396k Chinese documents plus 396k English translations. The two compressed files are approximately 115.75 MB and 118.84 MB respectively. The schema contains document ID, title, abstract, keywords, broad category and discipline labels; it is not full paper text. <https://huggingface.co/datasets/neuclir/csl>

The original CSL project describes 396,209 Chinese core-journal paper metadata records from 2010–2020, sourced from the National Engineering Research Center for Science and Technology Resources Sharing Service. It states an Apache License 2.0. <https://github.com/ydli-ai/CSL>

## Fit to AGI-100M

- Primary routing: `content_category=science-tech`, `language=zh`.
- Include only the `csl` Chinese split in the Chinese-science pilot.
- Keep `en_translation` separate; the dataset card identifies it as Google-translated English.
- Preserve document IDs, category/discipline, title/abstract/keywords, original URLs or source references where available, and dataset revision.
- Count title + abstract + keywords with the exact AGI-100M byte tokenizer after normalization and global deduplication.
- Treat this as a targeted quality/coverage supplement, not a large-scale corpus fill source.

## Rights and quality review

The Hugging Face card and original repository both state Apache-2.0. The dataset describes upstream collection from NSTR, so preserve the exact upstream provenance and review the applicable terms for the selected source material before changing the project status from pending. Audit sample quality, duplicate overlap with existing Chinese Wikipedia/web and other science sources, language purity, metadata completeness, and contamination against evaluation sets.

## Pilot gate

1. Pin the exact revision and download only `data/csl.jsonl.gz`.
2. Validate gzip integrity, JSONL schema, row count, UTF-8, empty fields and duplicate IDs.
3. Sample at least 200 documents across the 13 broad categories and 67 disciplines, with a fixed seed.
4. Measure Han-character share and language labels independently from the content category.
5. Run global exact/near deduplication and report overlap with current corpus.
6. Tokenize the post-dedup text with the 256-byte tokenizer; report exact token contribution.
7. Keep rights status pending until upstream provenance review is recorded.

## Evidence boundary

The repository metadata establishes a promising candidate and a declared license, not a completed project-level rights review, human quality review, or approved training source.
