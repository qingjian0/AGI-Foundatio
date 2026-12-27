# B4 fact-segmented retrieval pilot results — 2026-12-11

## Run and protocol

- Workflow: [48790065366](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48790065366)
- Candidate: EPI-005 backbone + FactSegmentedHeads
- Arm: B4 shared query/key matcher + evidence-conditioned answerability route
- Seeds: 17, 29, 43
- Steps: 1,000 per seed
- Batch size: 8
- Examples per condition: 32
- Conditions: 27 (4/8/12 facts × front/middle/end × 2/4/6-byte values)
- Train/OOD examples per seed: 1,728 each
- Answerable/unknown examples per split: 864/864
- OOD transformation: per-example deterministic bijective key renaming and fact-order shuffling
- Inference does not receive the gold target index or target value.
- All three seed jobs and the parser/mechanism contract job completed successfully.

## Results

| Seed | Train joint EM | OOD joint EM | OOD fact selection | OOD UNKNOWN | OOD extraction integrity | Train seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 100% | **100%** | 100% | 100% | 100% | 390.7 |
| 29 | 100% | **100%** | 100% | 100% | 100% | 508.7 |
| 43 | 100% | **100%** | 100% | 100% | 100% | 609.2 |

All 27 conditions were perfect for all three seeds on both train and OOD splits. Each OOD split had 864 answerable queries and 864 absent-key queries; route counts were exactly 864 answerable and 864 unknown.

Per-seed dataset hashes:

| Seed | Train dataset SHA-256 | OOD dataset SHA-256 |
|---:|---|---|
| 17 | `614c532b293ee8e909f7372a14481820aae1c291920b69a89d08b2603604e539` | `c08b98223ce579354306bd876b6f24fb607aa53cdc77b0823dc31323a0a7f23e` |
| 29 | `257a846216892add86d771cf43d4d4ef520bf625c04f610505ee083ee816cb47` | `a06e0ee4400e35a2005ce23316701fb47eac825fd240f380fd6e345034452d37` |
| 43 | `38515dd51555b195a47e82cb5c29e365e501659042ee44158eba3e31a3dff74` | `3b6c243356256bac8d05b6d529a22c6e3303cf0f38026898733a4650c6799592` |

Artifacts:
- Seed 17: `16525806222`
- Seed 29: `16525766945`
- Seed 43: `16525452760`

## Decision

**B4 passes the documented three-seed synthetic mechanism promotion gate.** It is the first EPI-005 retrieval arm in this sequence to reach 100% fact selection, unknown handling, and joint exact match on all 27 conditions across three independent seeds/dataset generations.

This is a strong result for structured retrieval, not a general-language or AGI result.

## Interpretation limits

1. **Value extraction is deterministic.** The parser provides key/value byte spans. The neural model selects the matching fact; the selected fact's value span is then extracted. Therefore value exact match is coupled to fact selection and is not evidence of a learned free-form copy head.
2. **The key space is small and symbolic.** OOD applies bijective renaming within the same 16-symbol hexadecimal key alphabet. This tests association under remapping and order changes, not unseen natural-language entity names.
3. **The benchmark remains synthetic.** It does not test paraphrases, semantic key matching, long documents, conflicting natural-language facts, or persistent cross-session memory.
4. **Parameter budget is not matched.** The backbone has 133,152 trainable parameters and the auxiliary heads add 18,634, for 151,786 total. This exceeds the 129,600 Foundation budget.
5. **No trained checkpoint was uploaded.** The current artifacts contain JSON reports only. Independent checkpoint reload/evaluation remains outstanding.
6. **No symbolic lookup baseline is included in the B4 runner.** Add it to the next benchmark revision so the model is compared against exact parser-based lookup and the oracle.

## Next steps

1. Save model and auxiliary-head state dicts for each seed; reload with `weights_only=True` and reproduce OOD metrics from the saved checkpoint.
2. Add a symbolic exact-lookup baseline and report B4's margin over it (expected to be zero on this exact structured task; the value is as a correctness ceiling and sanity check).
3. Extend the benchmark with randomized key strings, multi-character keys, Unicode keys/values, semantically equivalent key descriptions, distractor facts, and conflicting updates.
4. Parameter-match the auxiliary mechanism to the 129,600 Foundation budget before using this result in architecture ranking.
5. Keep B4 as a fact-selection/unknown-routing mechanism. Do not relabel parser extraction as learned copying.
