# AGI-100M data and compositional retrieval validation update — 2026-12-19

## Evidence scope and commit identity

- PR: #30, branch `research/agi-100m-from-scratch-v1`
- Branch HEAD when this report was prepared: `2cbfd8125ce16ead7db51c603222b50419f2f3c8`
- Latest-HEAD Foundation validation: [run 50472703861](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50472703861), success.
- Latest-HEAD six-source candidate pilot: [run 50472703901](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50472703901), pending at report time. The completed source evidence below comes from the preceding successful pilot run [50455735524](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455735524), whose HEAD was `7b22d54c3fd6dc818eca9a41010d601e1053f2f6`.
- Candidate C v5.2 compositional-key first-gate result: [run 50455735583](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455735583), on HEAD `7b22d54c3fd6dc818eca9a41010d601e1053f2f6`. The new-head Candidate C rerun was pending at report time.

## Chinese/science source candidate pilot

The completed six-source pilot assembled and validated all six expected shards:
- 44,000 raw candidate documents;
- 232,668,383 bytes;
- 43,837 documents after NFKC + collapsed-whitespace deduplication;
- 163 duplicate documents removed;
- 180 deterministic human-audit samples, 30 per source/config stratum;
- all 180 sampled text hashes verified against their source text;
- zero missing, empty, invalid, or unexpected shards.

Source allocation:
- Chinese general: FineWeb-2 cmn_Hani (10,000), FineWeb2-HQ cmn_Hani (10,000), ChineseWebText2.0-HighQuality (10,000), Ultra-FineWeb zh (10,000), CC-zh (2,000);
- Science/technology candidate: scientific-papers papers-3 (2,000).

All six source records remain `license_review_status=pending`. The five human annotation fields remain blank in the audit manifest. The source pilot is therefore a complete candidate sample and audit manifest, not a released training corpus. In particular:
- declared dataset licenses do not establish rights for every underlying work;
- Ultra-FineWeb exposes component-source counts (including Tele, CCI3, WanJuan, WuDao, SkyPile, MiChao, ChineseWebText and IndustryCorpus), requiring component-level provenance and rights review;
- scientific-papers papers-3 must be language-classified document by document before it is counted as Chinese-language material;
- source approval, human quality labels, and tokenization/release validation are still separate gates.

The new pilot rerun on HEAD `2cbfd812...` was pending at report time; do not treat the previous successful run as a completed rerun on the current HEAD.

## Candidate C v5.2 compositional-key first gate

The completed run executed 30 cells across 10 model seeds and 3 dataset seeds, with 400 optimizer updates per cell. All cell jobs completed successfully; the aggregate gate failed on generalization thresholds rather than training execution.

Aggregate metrics:
- mean learned OOD exact match: 95.6519%;
- shuffled-values control: 0.0403%;
- latest-slot control: 4.0323%;
- train-fit gate: pass;
- exact 129,600-parameter budget: pass;
- train/OOD pair, schedule, map, and history split disjointness: pass;
- learned-vs-control margin gate: pass.

Failed gates:
- OOD exact-match requirement for 4–32 facts: failed;
- OOD exact-match requirement for 64 facts: failed;
- all fact-count and query-type subgroups at least 90%: failed.

Map-clustered macro means by fact count were 100.00% (4), 99.58% (8), 99.64% (16), 98.91% (32), and 92.27% (64). The high map-clustered averages do not override the failed aggregate micro/subgroup gates. This is evidence of strong performance on the synthetic associative byte-retrieval task with a remaining distribution/subgroup generalization gap, not a passed first gate.

The artifact explicitly limits interpretation to synthetic byte-level associative retrieval. It does not establish natural-language retrieval, general reasoning, or AGI capability.

## Next experiments

1. Break down the failed gates by fact count × query type × dataset seed; publish both micro and map-macro metrics.
2. Inspect low-performing cells and map clusters; distinguish optimization variance from systematic query/fact-count failure.
3. Keep the 129,600-parameter budget and disjoint split contract fixed while testing targeted curriculum and representation changes.
4. Require the new-HEAD rerun to reproduce the aggregate report before promoting Candidate C.
5. Complete human annotations, language review, component-level provenance, and source-rights review before adding any pilot rows to the production mixture.

## Release and training boundary

This pilot does not add its raw candidate bytes to the existing SentencePiece corpus token count. Do not mix byte totals or byte-tokenizer units with SentencePiece-token accounting. No source is approved for formal pretraining by this report. The AGI-100M formal pretraining run count remains zero.
