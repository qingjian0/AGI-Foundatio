# Factorized retrieval diagnostic v1

## Motivation

The corrected five-task v0.2 pilot completed 25/25 candidate-seed runs. EPI-005 led the five-candidate macro OOD ranking at 56.06%, but delayed-retrieval OOD exact match remained 0.47%. Other candidates ranged from 0.00% to 0.63% on that task. The composite score therefore does not isolate the retrieval failure.

## Design

This diagnostic trains and evaluates only retrieval. It explicitly separates two subskills in the generated answer:

- Key localization: predict the target fact's position in the fact list.
- Value copying: reproduce the value attached to the queried key.

The target format is P-position-V-value. Metrics report key-localization accuracy, value-copy exact match, joint exact match, and byte accuracy independently. Position and value are parsed separately, so an invalid position token does not automatically turn a correctly copied value into a copy error.

A 3x3x3 factorial grid varies:
- Fact count: 4, 8, 12.
- Target fact position: front, middle, end.
- Value length: 2, 4, 6 digits.

The compact prompt uses one-character hexadecimal keys and a 128-byte maximum. Keys are randomly assigned to facts independently of fact-list position, so the queried key does not reveal the answer position. Train and OOD target values are sampled from disjoint halves of the same fixed-width numeric namespace; fact counts, key alphabet, positions, and value-length distributions remain matched. The OOD split therefore tests new key-value assignments rather than a shifted key-ID range.

## Compute plan

- Candidates: EPI-005 and V2-024, the top two in the v0.2 five-task pilot.
- Seeds: 17, 29, 43.
- 32 examples per factor cell, 864 train and 864 OOD examples per seed.
- 2,000 optimizer steps, batch size 8.
- Six jobs total, max parallelism 3.
- Aggregate validates all candidate/seed reports and summarizes every factor cell.

## Interpretation

This is a controlled synthetic diagnostic, not a language-model benchmark or general-intelligence score. A high localization score with low value-copy score indicates a copying bottleneck; the reverse indicates a key-selection bottleneck. If both remain low, the next experiment should isolate attention/position representation before changing architecture families.
