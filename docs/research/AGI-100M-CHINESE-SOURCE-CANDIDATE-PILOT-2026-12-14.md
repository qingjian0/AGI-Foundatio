# AGI-100M Chinese/science source candidate pilot — 2026-12-14

## Scope

This pilot samples six pinned candidate shards intended to expand Chinese general text and science/technical data:

- fineweb2-cmn: HuggingFaceFW/fineweb-2, cmn_Hani
- cc-zh: TiWu-Lab/CC-zh
- ultrafineweb-zh: openbmb/Ultra-FineWeb, zh split
- fineweb2-hq-cmn: epfml/FineWeb2-HQ, cmn_Hani
- chineseweb2-highquality: Morton-Li/ChineseWebText2.0-HighQuality
- scientific-papers-3: scientifi-papers/scientific-papers, papers-3

The configuration pins dataset revisions, a sample ceiling of 10,000 records for the Chinese shards / 2,000 for the scientific shard, and a 100 MB output ceiling per shard. All licenses are candidate metadata only; none is approved for training by this workflow.

## First observed execution

Workflow run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/49123874420

Five of six collection jobs completed and uploaded shard artifacts. The cc-zh collector was cancelled after its download step had started; the log records a GitHub Runner shutdown/cancellation signal rather than a dataset parsing traceback. Consequently no cc-zh.jsonl shard or sidecar was uploaded.

The assembler downloaded five candidate artifacts, then failed at its hard-coded file-count check. The artifact upload step still ran and uploaded a partial raw-shard pack (artifact ID 16680621552, 89,714,770 bytes); the previous workflow did not emit a machine-readable missing-shard summary or a human-audit sample.

This run is partial. Its five successful shards are useful for troubleshooting and source-level review, but they are not a six-source candidate mixture and must not be compared as a completed source set.

## Reliability correction

Added scripts/summarize_source_candidate_pilot.py and tests. The summary utility:

1. Lists expected, present, missing, empty and unexpected shard names.
2. Requires each present JSONL shard to have its metadata sidecar.
3. Recounts JSONL records and bytes and checks them against the sidecar.
4. Recomputes each shard SHA-256 and checks it against the collector manifest.
5. Records dataset ID/config/revision, declared license, review state, filters and per-component source counts.
6. Emits a partial_candidate_sample_incomplete_sources summary even when one or more shards are missing.
7. Separately supports --require-complete, which exits non-zero unless every expected shard is present, non-empty and validated.

The workflow now attempts a stratified audit sample from whatever valid shards are available, writes the candidate completeness report, then runs a separate six-source completeness gate. The upload step remains if: always() so a failed completeness gate retains its diagnostic package.

## Human-audit provenance distinction

The successful human-audit sampling run 49123874456 generated artifact agi-100m-acquired-mixture-human-audit-v1 (ID 16680216673, 2,409,227 bytes). Its workflow explicitly verified acquisition run 48792598391 and that run's source artifact before sampling. It belongs to the earlier eight-category acquired-mixture snapshot; it is not an audit of the six-source candidate pilot above.

The new candidate pilot must generate and annotate its own sample after all six shards have been collected and validated.

## Current evidence boundary

- The 2026-12-11 eight-category acquisition sample remains strongly token-skewed: science-tech 55.27%, zh-general 8.92%, math-logic 1.31%.
- The older full-corpus candidate from 2026-12-10 totals 1.562B SentencePiece tokens, below the 2B planning target; its release gate was false.
- The six-source candidate pilot run above is incomplete and provides no six-source mixture ratio.
- Human audit labels for the earlier eight-category sample are still blank; no human label accuracy has been computed.
- The source review register still marks the earlier registered sources as pending. Candidate dataset metadata in this pilot is not equivalent to a record-level rights review.
- No new corpus version is frozen and no formal AGI-100M pretraining result follows from this pilot.

## Next measured gates

1. Complete all six pinned candidate shards and inspect exact content/metadata hashes.
2. Run NFKC/whitespace exact dedup plus cross-source near-dedup on the union, preserving source priority and overlap reports.
3. Retokenize using the project's pinned SentencePiece model; report tokens, not document quotas or source-reported words.
4. Compare actual Chinese/science token contribution against the target mixture and the existing corpus snapshot.
5. Annotate the stratified human sample and report category/source relevance/language/quality metrics with stratum weights.
6. Complete source and underlying-content rights review, privacy/PII screening, and benchmark contamination screening before any release candidate is frozen.
