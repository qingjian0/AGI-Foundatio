# G3 delayed-retrieval benchmark v0.2

## Why v0.1 needs a follow-up

The completed G3 v1.1 screen reported 0% delayed-retrieval OOD exact match for all 200 candidates. Inspection of HIE-005's five raw reports showed a large train/OOD gap: training delayed-retrieval exact match was approximately 85% across seeds, while OOD remained 0%.

The v0.1 prompt was 189 UTF-8 bytes, while HIE-005 had a 128-byte context window. The training/evaluation harness truncates inputs to the model context window, so part of the fact list was invisible. The task also assigned sequential train keys K0000-K0031 and OOD keys K1000-K1031, introducing a key-ID range shift.

## v0.2 changes

- Compact prompt format: `<F>facts;Q=key <ANSWER>`, with maximum length below 128 bytes.
- Random four-digit key IDs sampled from one shared distribution.
- Train and OOD key IDs are disjoint partitions of the same sampled ID pool.
- Target value IDs are also disjoint partitions of one shared six-digit distribution.
- Other four tasks retain their v0.1 definitions for a controlled focused diagnostic.
- The runner records benchmark version and maximum prompt length; aggregation rejects any prompt longer than the model context.

## Pilot design

Five candidates: HIE-005, V2-021, V2-025, EPI-005, V2-024. Five seeds: 17, 29, 43, 71, 101. Each candidate/seed run uses 2,000 optimizer steps, batch size 8, and 128 examples per task in both train and OOD splits. The pilot has 25 reports.

The pilot is diagnostic only. It determines whether the corrected retrieval task is learnable and whether the shortlist ordering changes. It does not replace the completed v1.1 full-portfolio ranking.
