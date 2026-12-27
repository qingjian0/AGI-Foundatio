# Pinned multilingual export coverage and provenance (2026-12-24)
Base integration/anc-unified-20261222 at 1aba7514f55f3e9541b777941a49ebea9d6ba8b9. This is engineering metadata evidence, not source approval or a corpus release.
## Actual upstream metadata
HuggingFaceFW/fineweb-2 revision af9c13333eb981300149d5ca60a8e9d659b276b9, README card blob 67fa474443e4c2a3a8f1b9f19502898a1d86ef29, 329009 bytes. Card advertises 1,870 distinct configs; data directory paged inventory contains 3,783 folders including 1,870 _removed variants, 43 nonremoved unadvertised folders, zero advertised missing folders. Exact existing selector excludes cmn_Hani and yue_Hani; no eng/zho configs are present. 1,868 selected configs. Policy unchanged; other Sinitic codes such as hak/lzh/nan/wuu remain unless the source review explicitly changes the contract. Never select unadvertised or _removed folders. Metadata-only ledger: corpus/metadata/fineweb2-af9c133-config-inventory.json. No dataset records were downloaded or sampled.
## Defects and repair
Old exporter resolved all configs then sequentially drained each. With a small global record cap, it could open only the first config while listing all resolved configs. Export manifest now distinguishes eligible, selected, started, and actually exporting configs, reports per-config scanned/skipped/exported rows and UTF-8 bytes, and binds each staged row to actual loader dataset_id/revision/config/split. Preserves upstream language_script, language_score, dump, date, file_path, minhash_cluster_size, top_langs, wordlist_ratio separately without recasting these as verified facts.
Known pinned FineWeb2 multilingual selector must match the metadata ledger exactly before streaming. An explicit config inventory may be supplied for another revised selector; dataset/revision and derived selection must agree. No ledger is an approval. Source approval remains required before resolver/stream calls; now rejects duplicate or stale approval bindings (dataset/revision/config/split) and requires record-license basis when applicable, matching the existing source-review contract. No actual approval rows added. Missing or nonfinite language score cannot meet a positive threshold.
## Bounded opt-in selection
A config plan is not an approval. It binds source/dataset/revision/split and provides a nonempty ordered subset of eligible configs, a positive accepted-record cap and a raw-scan cap (>= accepted-record cap), and optional positive UTF-8 text-byte cap per config. A global accepted-record cap smaller than sum of the plan capacities is rejected before any row access. Per-config scanning stops before an extra raw pull; oversized whole documents are skipped, never truncated. Empty or filtered configs are reported as started even if no accepted records. The default remains sequential and may cover only part of the selector; coverage is audited rather than inferred from resolution. No round-robin claim. Avoid opening thousands of concurrent streams. Example schema (illustrative, NOT approved):
```json
{
  "schema_version": "agi-hf-config-plan-v1",
  "source_id": "fineweb2_multilingual_other",
  "dataset_id": "HuggingFaceFW/fineweb-2",
  "revision": "af9c13333eb981300149d5ca60a8e9d659b276b9",
  "split": "train",
  "configs": [
    {"config": "aai_Latn", "max_records": 100, "max_scanned_records": 300, "max_text_bytes": 1000000}
  ]
}
```
Use --config-plan PATH only after independent source approval. Optional --config-inventory PATH. Plan, inventory and generated staging file fingerprints recorded; never overwrite existing output or manifest; remove newly created partial output on errors. Dataset ID, config and source policy registry remain unchanged.
## Validation
59 tests passed locally, 37 subtests. In a synthetic fixture across the exact 1,868 metadata-selected configs, 5,604 raw fixture records scanned, 1,868 blank rejected, 3,736 exported, 11,208 UTF-8 bytes (all synthetic), exact independent per-config cap and no extra raw pull. Verified mismatch, duplicate/stale approvals, excluded config, nonfinite score, whole-record cap, failed stream cleanup, actual provenance and manifest hashes. Fixed existing synthetic provenance test to use a fixture-specific URL policy instead of an unknown source lacking a URL; production policy unchanged.
Prior to opening any actual dataset source, the human approval and record licensing review must complete. At base the approval manifest is empty (0/14 active sources). This work does not establish formal training data, raw source rights, a balanced final corpus, or new model capability.
