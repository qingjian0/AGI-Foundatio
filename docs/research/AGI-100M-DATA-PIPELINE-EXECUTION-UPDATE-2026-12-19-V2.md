# AGI-100M data pipeline execution update — 2026-12-19 (v2)

## Evidence identity

- PR #30: `research/agi-100m-from-scratch-v1`
- Verified HEAD at report creation: `9518c70767be34495c01fc051ce97b14332bef62`
- Foundation validation run: [50437460111](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460111) — Success.
- Human-audit sampling run: [50437460128](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460128) — Success.
- Chinese/science candidate pilot run: [50437460114](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460114) — Success, including assembler.

## Chinese/science candidate pilot

The six pinned candidate shards all collected, validated, and assembled:

| Source | Records | JSONL bytes | Declared license | Review |
|---|---:|---:|---|---|
| HuggingFaceFW/fineweb-2 (cmn_Hani) | 10,000 | 52,852,540 | ODC-BY | Pending |
| epfml/FineWeb2-HQ (cmn_Hani) | 10,000 | 51,588,513 | ODC-BY | Pending |
| Morton-Li/ChineseWebText2.0-HighQuality | 10,000 | 36,264,161 | Apache-2.0 | Pending |
| openbmb/Ultra-FineWeb | 10,000 | 47,620,432 | Apache-2.0 | Pending |
| TiWu-Lab/CC-zh | 2,000 | 7,164,603 | ODC-BY | Pending |
| scientifi-papers/scientific-papers (papers-3) | 2,000 | 37,178,134 | CC-BY-4.0 | Pending |
| **Total** | **44,000** | **232,668,383** | — | **0 approved** |

- All 6/6 shards were present and validated; no missing, empty, invalid, or unexpected shards.
- NFKC + collapsed-whitespace deduplication removed 163 duplicates; 43,837 documents remain in the pilot audit population.
- A deterministic 180-document audit sample was produced: 30 documents per source/config stratum.
- All 180 content hashes were verified against source text.
- All five human annotation fields remain blank; the audit artifact explicitly says `sample_manifest_only_pending_human_review`.
- The six new source entries remain pending. A declared license string is not an approval.

The science-papers shard is a science/technology content source, not a Chinese-language source by default. Keep content category and language as separate dimensions. The previous sample diagnostic found the sampled scientific-paper texts were Latin-script, so this source must not be counted as Chinese science without document-level language evidence.

## Existing integrated corpus audit

The latest integrated-mixture audit artifact retains a population of 846,685 documents and a 600-row stratified sample (50 per 12 strata). Hash provenance: 546 source hashes verified against text and 54 derived from UTF-8 text. Five annotation fields are still blank. This is an audit sample, not completed human review.

## Token-budget reconciliation

The previously recorded integrated snapshot remains 1,207,648,609 SentencePiece tokens against a 2B SentencePiece target (60.38% arithmetic coverage). It is not updated by the new 44,000-record pilot: the new pilot is raw candidate JSONL, not tokenized additions to the frozen corpus.

Category gaps from that older snapshot remain uneven: Chinese general 79,813,135 / 640M; English general 108,544,337 / 360M; science/technology 49,143,730 / 200M. Math/logic and education are above their earlier category quotas and should not receive blind top-up. These are historical SentencePiece counts, not byte-token counts.

## Release state

- Existing five-source review register: 5 pending, 0 verified.
- New Chinese/science candidate pilot: 6 pending, 0 approved.
- Human audit annotations: 600 integrated + 180 candidate rows still unlabelled.
- No frozen production train/validation/test manifest.
- Formal AGI-100M pretraining runs: 0.

Next engineering sequence: complete weighted human annotation; review exact revision/config and upstream component rights per source; deduplicate candidate additions against the integrated corpus; tokenize with the selected canonical tokenizer; then regenerate a release manifest with complete provenance and split isolation. Do not mix the SentencePiece track with the separate 256-byte-token architecture track.
