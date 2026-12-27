# Native arithmetic primitive curriculum and rehearsal study
Source parent 2baff71b5adc52977941f46a9125f5a34ccf8551. Main ba887b5 adds a separate fixed-weight feedback pilot; this is the native from-zero comparison line, not that external-model system experiment. Synthetic finite arithmetic only, no formal corpus or GPU. Models: ANC 24,530 and tied attention 24,564 parameters. Seeds 17/29/43, train moduli 3/5/8/11/14, heldout within-modulus operand combinations and moduli 7/13/17. Same frozen split as prior native modular study; raw arithmetic/remainder primitives derived strictly from observed training keys. Raw operand pairs may be visible under other training moduli by design; no target labels for heldout modulus are trained.
## Matched task curriculum
All prompts ten bytes, output three decimal digits plus EOS, 13 model input bytes and four supervised labels per example. Balanced epoch shuffle over 682 observed keys; 148 heldout within-modulus keys. 32 examples/update, exact same key schedule across arms. Full-only baseline, mixed 16 full/8 raw/8 remainder, sequential 800 primitive-only then 800 full-only (same total task allocation as mixed). Primary free native full output without external dispatch. Separately evaluate raw arithmetic, remainder with correct raw (teacher diagnostic), and two-call composition with model-generated raw (external coordination; not native primary).
18 actual random-init training runs, 28,800 updates, 11,980,800 processed input bytes, 3,686,400 labels. All arms fail previous seen>=95%, within>=80%, all unseen>=80%, gain>=15-point gate.
| architecture / arm | seen full | within full | mod7 full | mod13 full | mod17 full |
|---|---:|---:|---:|---:|---:|
| ANC direct |45.60%|20.05%|38.10%|25.05%|17.01%|
| ANC mixed |36.41%|22.75%|42.18%|21.50%|16.26%|
| ANC sequential |47.41%|29.28%|42.52%|30.87%|18.45%|
| attention direct |65.05%|17.12%|35.03%|14.60%|13.96%|
| attention mixed |42.47%|20.05%|40.14%|18.24%|11.36%|
| attention sequential |72.48%|22.75%|29.59%|23.96%|11.82%|
Mixed ANC raw/teacher remainder/composed on mod13 37.97%/34.81%/27.02%, native full only 21.50%; attention 45.66%/29.49%/26.43%, full only 18.24%. Auxiliary tasks are learned partially, but composing them natively and transferring to unseen modulus remain weak.
## Exact midpoint and matched rehearsal
Replayed the first 800 steps of all six sequential runs; the 800 loss values exactly matched original per-update logs. 4,800 duplicate replay updates explicitly distinct from new training. From those exact midpoint states, resumed model/AdamW/RNG/sampler and final 800 updates with 24 full/4 raw/4 remainder per batch instead of 32 full; same key schedule verified from a separately regenerated last-800 sampler digest, same total supervised labels and inputs.
| Architecture / measure (seen examples) | midpoint | original final full-only | 25% primitive replay final |
|---|---:|---:|---:|
| ANC raw |38.51%|16.57%|35.73%|
| ANC remainder given true raw |49.61%|15.93%|52.79%|
| ANC native full |9.43%|47.41%|38.66%|
| attention raw |42.57%|18.52%|50.78%|
| attention remainder given true raw |78.40%|25.17%|74.58%|
| attention native full |6.50%|72.48%|61.09%|
Six additional valid rehearsal runs, 4,800 new updates. Rehearsal preserves primitives but replaces 25% of full-task updates (tradeoff). ANC mod13 native full falls from 30.87% to 23.18%, while two-call composed improves 10.36%→24.36%; attention mod13 full 23.96%→25.15%, external composed 13.41%→25.15%. No variant promoted. This is direct evidence for interference/forgetting during task switching, not solely lack of arithmetic knowledge.
An initial rehearsal driver had a missing restore and report-variable error: six 800-update runs accidentally started from scratch, excluded from all controlled results. Retained error logs/checkpoint hashes separately, fixed driver, ran six correct restored arms. Totals: 30 valid runs, 38,400 valid updates (including 4,800 exact midpoint replay), 15,974,400 input bytes, 4,915,200 labels, plus 4,800 invalid updates outside comparisons. No public checkpoints.
Reproduction: scripts/native_algebra_study/modulus/study_primitive_curriculum.py, replay_primitive_midpoint.py, continue_primitive_replay.py; use PYTHONPATH=repo/src, Python/PyTorch CPU, OMP_NUM_THREADS=1, three seeds, two arches, 1600 for initial, 800 each midpoint/rehearsal. No data downloads. Primary outputs always full-vocab greedy generation, only independent scoring uses oracle; two-call diagnostic explicitly external. Next priority: retain primitive capabilities while testing verifier feedback on the same native initial answer, with hidden final check and matching budget; do not claim an existing model capable of general arithmetic.
