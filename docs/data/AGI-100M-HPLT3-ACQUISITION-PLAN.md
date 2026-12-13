# AGI-100M HPLT 3.0 acquisition planning

HPLT 3.0 is hosted on the Sigma2 NIRD data lake, not Hugging Face. The HPLT planner creates a reproducible shard-selection manifest from the official language map; it does not download corpus payloads.

## First pilot: simplified Chinese WDS 10

~~~bash
python scripts/plan_hplt_acquisition.py \
  --language cmn_Hans \
  --min-wds 10 \
  --max-wds 10 \
  --max-shards 1 \
  --output artifacts/hplt-cmn-hans-wds10-plan.json
~~~

The live HPLT v3 manifest lists 91 cmn_Hans shards. The language map has one WDS=10 shard and 32 WDS=9 shards. The first pilot therefore selects only 10_1.jsonl.zst; the next controlled expansion can select WDS 9 with a strict shard cap.

For deterministic offline tests, pass a saved copy of the map with --map-file path/to/cmn_Hans.map. The output records the pinned HPLT README revision, map URL, checksum URL, selected WDS bins, per-bin shard counts, and a pending rights state.

## Non-negotiable metadata

Keep the per-document text, original URL, crawl ID, language predictions, WDS document scores, PII annotations, cluster size, and HPLT record ID when the eventual downloader is implemented. Do not flatten away PII or source provenance before quarantine and audit.

HPLT's CC0 statement is explicitly limited to the packaging; it does not grant rights to the extracted webpage content. Chinese is not globally deduplicated in HPLT 3.0. All downloaded documents must remain pending until source-rights review, privacy screening and project-level exact/near dedup are complete.

The HPLT published token statistics use the Gemma 3 vocabulary. Recount every acquired document using the AGI-100M SentencePiece tokenizer before measuring against the project's 2B-token plan.
