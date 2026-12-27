# G4.1 Scaled Pilot — Results and Decision

## Run provenance

- Commit: `131500e78c9e377fa8687557d1850dd5655829c7`
- PR: [#45](https://github.com/qingjian0/AGI-Foundatio/pull/45), Open Draft
- Workflow: [run 48959821922](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48959821922)
- Configuration: EPI-005, B0-B3, seeds 17 and 29, 400 steps, batch size 4, four answerable examples per fact-count bucket.
- Fact counts: 4, 8, 12, 16, 24, 32.
- Per run: 24 answerable + 24 generated-unknown training examples.
- All eight jobs completed successfully and uploaded JSON artifacts.

## Results

Answerable-only exact match (not joint EM):

| Arm | Seed | Train | Assignment OOD | Key OOD | Format OOD | Unknown OOD accuracy |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 17 | 87.5% | 0% | 0% | 0% | 75.0% |
| B0 | 29 | 75.0% | 0% | 0% | 0% | 75.0% |
| B1 | 17 | 79.2% | 4.2% | 0% | 4.2% | 66.7% |
| B1 | 29 | 70.8% | 0% | 0% | 0% | 54.2% |
| B2 | 17 | 100.0% | 0% | 0% | 0% | 0% |
| B2 | 29 | 100.0% | 0% | 0% | 0% | 0% |
| B3 | 17 | 95.8% | 0% | 0% | 0% | 62.5% |
| B3 | 29 | 87.5% | 0% | 0% | 0% | 20.8% |

B0/B1/B3's joint scores are partly supported by unknown classification and must not be presented as retrieval performance. B2 memorizes answerable training rows perfectly but has zero answerable OOD exact match.

## Mechanism diagnosis: B2/B3 cross-controls

C0 (oracle locator + oracle copy) is 100% on every non-empty answerable split for both seeds. This validates the labels and oracle data path.

C1 (oracle locator + learned copy) is weak, generally 0–16.7% across splits. C2 (learned locator + oracle copy) is also weak, generally 0–25%. C3 (both learned) is 0% across the tested splits.

The failure is therefore not just an unknown-routing problem: learned localization and learned value copying both fail under assignment/key/format shifts.

## Data audit status

The current audit workflow passed on commit 131500, but its invocation used only one example per fact-count bucket and its audit covered only the explicit unknown_ood rows. The scaled pilot used four examples per bucket and generated unknown augmentation separately for train and each OOD split. Therefore the existing audit does not fully certify all scaled-run unknown augmentations or cross-split absent-key uniqueness.

This gap is addressed in the follow-up audit v0.4: run the same augmentation path for every split, verify absentness, namespace and suffix shape, metadata-to-prompt agreement, within-split uniqueness, and zero cross-split absent-query overlap at the scaled sample count.

## Decision

- Do not promote B0-B3 or rank EPI-005 from this pilot.
- Do not start the formal three-seed matrix yet.
- Do not proceed to G5 or merge PR #45.
- Next model experiment should change the learning signal, not merely add steps: compare pooled query-key representations and explicit fact-key/value-span alignment against the current final-token-to-absolute-byte-pointer heads.
- Add fact-count extrapolation (64/128) only after in-range answerable retrieval is non-zero and reproducible.

No general language, reasoning, or AGI capability claim is made from this synthetic mechanism benchmark.
