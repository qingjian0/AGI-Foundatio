# AGI-100M Chinese/science source pilot and retrieval gate update — 2026-12-19 (v3)

## Evidence identity

- PR #30 branch: `research/agi-100m-from-scratch-v1`
- Evidence HEAD: `7b22d54c3fd6dc818eca9a41010d601e1053f2f6`
- Chinese/science candidate pilot: [run 50455735524](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455735524), all six collection jobs and assembly successful.
- Foundation validation: [run 50455735512](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455735512), successful.
- Candidate C v5.2 compositional-key validation: [run 50455735583](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455735583), workflow failed its aggregate quality gate despite successful per-cell jobs.

## Chinese/science candidate pilot

The pilot collected and validated all six pinned candidate shards:

| Source | Candidate records | Bytes | Declared license | Review |
|---|---:|---:|---|---|
| HuggingFaceFW/fineweb-2, cmn_Hani | 10,000 | 52,852,540 | ODC-BY | pending |
| epfml/FineWeb2-HQ, cmn_Hani | 10,000 | 51,588,513 | ODC-BY | pending |
| Morton-Li/ChineseWebText2.0-HighQuality | 10,000 | 36,264,161 | Apache-2.0 | pending |
| openbmb/Ultra-FineWeb | 10,000 | 47,620,432 | Apache-2.0 | pending |
| TiWu-Lab/CC-zh | 2,000 | 7,164,603 | ODC-BY | pending |
| scientifi-papers/scientific-papers, papers-3 | 2,000 | 37,178,134 | CC-BY-4.0 | pending |
| **Total** | **44,000** | **232,668,383** | | |

All six shards are present and validated; no missing, empty, invalid, or unexpected shard was reported. The deterministic NFKC plus collapsed-whitespace deduplication removed 163 duplicate documents, leaving 43,837 candidate documents.

The audit manifest contains 180 samples: 30 from each source/configuration stratum. All 180 content hashes were verified against source text. The five human annotation fields remain blank: audited category, source relevance, language, quality, and audit notes.

All six source license review statuses remain `pending`. Declared dataset licenses do not establish rights for every underlying work. The pilot is a complete candidate sample, not a released training corpus. In particular, the 2,000 scientific-papers records are categorized as science-tech candidates and should not be counted as Chinese-language tokens without document-level language verification.

## Candidate C v5.2 compositional-key gate

The aggregate artifact records 30 cells, 10 model seeds, 3 dataset seeds, and 400 optimizer updates. All per-cell training jobs completed successfully, but the aggregate quality gate status is `failed`.

| Gate | Result |
|---|---|
| All training-fit checks | pass |
| OOD 4-to-32 fact threshold | fail |
| OOD 64-fact threshold | fail |
| All fact/query subgroups threshold | fail |
| Learned model beats shuffled and latest-slot controls by 50 pp | pass |
| Pair/schedule/map/history splits disjoint | pass |
| Exact parameter budget | pass |

The map-clustered OOD mean exact scores were 100.00% (4 facts), 99.58% (8), 99.64% (16), 98.91% (32), and 92.27% (64). The 64-fact mean alone does not override the failed aggregate subgroup and confidence-bound gates. This result supports the learned associative mechanism over the specified controls in this synthetic task, but it does not pass the full compositional generalization gate and does not establish natural-language reasoning or general AGI capability.

## Corpus and training release boundary

- Candidate pilot records are raw candidate JSONL, not SentencePiece tokens.
- The existing 1.207648609B SentencePiece-token corpus snapshot remains a separate accounting object; these 44,000 raw records have not been added to its token count.
- Human review and source-rights review remain incomplete.
- No candidate pilot record is approved for formal pretraining by this report.
- Formal 100M pretraining runs remain 0.

## Next actions

1. Complete human annotation of the 180 stratified samples and record reviewer identity.
2. Review each source's dataset license, upstream components, and underlying-work rights before changing any source status.
3. Run document-level language classification for the scientific-papers candidate shard.
4. Diagnose the Candidate C failed OOD and subgroup gates; preserve the passing control and split checks.
5. Rebuild and validate the SentencePiece corpus snapshot only after the source and human-audit gates are satisfied.
