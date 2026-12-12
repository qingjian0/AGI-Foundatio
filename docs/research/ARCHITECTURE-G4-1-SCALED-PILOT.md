# G4.1 Scaled Pilot Protocol

## Motivation

The seed-17 micro-pilot used one answerable training row per fact-count bucket (six answerable plus six generated unknown rows). Perfect training EM in B0, B1, and B3 coexisted with near-zero answerable OOD retrieval. This is severe undercoverage, not an architecture ranking.

## Evaluation corrections

- Report answerable-only exact match separately from joint exact match.
- Report false-unknown rate on answerable examples.
- Report unknown false-accept rate on unknown examples.
- Generate absent query keys from the same 64-key namespace and suffix range as answerable keys; the missing key must not be inferable from a special prefix or unseen suffix range.
- Constrain predicted position indices to [0, fact_count); this is a structural output constraint, not target-position leakage.
- Run C0-C3 only for B2/B3, where both locator and pointer-copy heads receive training. B0/B1 pointer-copy controls are inapplicable because those heads are untrained.

## Expanded pilot

The scaled workflow runs B0-B3 at seeds 17 and 29, 400 optimizer steps, batch size 4, and four answerable examples per fact-count bucket. This yields 24 answerable plus 24 unknown training examples per seed.

This remains a pilot, not a formal model ranking. Promote to a three-seed matrix only after:
1. C0 is 100% on every non-empty answerable split.
2. B2/B3 answerable-only EM, locator accuracy, and copy accuracy are reported independently.
3. False-unknown and unknown false-accept rates are visible.
4. Results are directionally consistent across seeds 17 and 29.
5. Training runtime and loss are stable.

## Prior seed-17 micro-pilot

Run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48959011365

All four jobs completed. The artifacts showed weak answerable retrieval despite high training EM, poor learned copying, and weak learned localization. B3's unknown routing was stronger, but it did not establish answerable retrieval.

No AGI capability claim is made from this synthetic mechanism benchmark.
