# B3 route-loss weight sweep results — 2026-12-11

## Scope and provenance

- Candidate: EPI-005
- Arm: B3 (locator + pointer-copy + answerability route)
- Workflow: [48786089813](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48786089813)
- Commit: `603bb6ed008e6cb44b3cda30822355d737641875`
- Seeds: 17 only
- Steps: 1,000
- Batch size: 8
- Conditions: 27 (4/8/12 facts × front/middle/end × 2/4/6-byte values)
- Train/OOD examples: 1,728 each; answerable and unknown each 864
- Localization loss weight: 0.1
- Pointer loss weight: 0.1
- Route loss weights: 0.05, 0.25, 0.5, 1.0
- All four workflow jobs and contract tests completed successfully.
- Artifacts: 16525311524 (0.05), 16522669662 (0.25), 16525070750 (0.5), 16523193452 (1.0).

This is a one-seed diagnostic sweep, not a multi-seed promotion experiment.

## OOD results

| Route weight | Joint EM | Key localization | Exact value copy | Unknown accuracy | UNKNOWN route | Locator + AR | Pointer-copy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 45.255% | 3.588% | **1.042%** | 90.046% | 1,550 | 120 | 58 |
| 0.25 | 48.380% | 1.273% | 0.000% | 96.759% | 1,673 | 55 | 0 |
| 0.5 | 43.634% | **4.745%** | 0.116% | 87.269% | 1,508 | 201 | 19 |
| 1.0 | **49.421%** | 0.463% | 0.000% | **98.843%** | 1,708 | 20 | 0 |

The joint score is misleading when read alone. At route weight 1.0, joint EM is highest because the model predicts UNKNOWN on 1,708/1,728 examples; it still has 0% exact value-copy accuracy.

At weight 0.25 and 1.0, no example selected the pointer-copy route. Weight 0.5 increased locator routing but produced only 0.116% OOD exact copy. Weight 0.05 is the least collapsed setting for pointer use, but its 1.042% OOD exact copy remains far below the promotion threshold.

## Training results

| Route weight | Joint EM | Key localization | Exact value copy | Unknown accuracy | UNKNOWN route | Locator + AR | Pointer-copy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 45.023% | 5.208% | 2.894% | 88.542% | 1,511 | 144 | 73 |
| 0.25 | 47.975% | 1.852% | 0.347% | 95.833% | 1,656 | 71 | 1 |
| 0.5 | 44.792% | 4.861% | 1.736% | 88.889% | 1,533 | 178 | 17 |
| 1.0 | 49.306% | 0.579% | 0.579% | 98.380% | 1,703 | 25 | 0 |

The same collapse is visible on training data. This is not merely an OOD-only generalization gap.

## Interpretation

1. **Increasing route-loss weight does not repair B3.** It makes the route head increasingly favor the autoregressive UNKNOWN path.
2. **Joint EM is not a sufficient headline metric.** It rewards correct UNKNOWN predictions and can hide a complete failure on answerable examples.
3. **The best observed copy setting is still weak.** Weight 0.05 reaches only 1.042% OOD exact copy and 3.588% localization.
4. **Weight 0.5 improves localization slightly but not copying.** More locator routes do not translate into correct pointer-copy decisions.
5. **No B3 route weight is eligible for promotion.** All results are one-seed diagnostics and all settings fail the answerable retrieval/copy objective.

## Next experiment

The next step is not another blind route-weight sweep. B4 tests a more structured decomposition:

- parser-provided fact/key/value boundaries;
- shared neural query/key matching over fact keys;
- route classification conditioned on match-score evidence;
- deterministic extraction of the value span from the model-selected fact.

B4's value extraction is a parser contract, not a learned byte-copy capability. Its primary learned capability is selecting the correct fact and distinguishing absent keys. The three-seed 1,000-step B4 pilot is tracked separately.

For B3, retain the per-class route diagnostics and inspect route logits, class-conditioned route loss, gradient norms, and pointer/localization loss scales only if a later architecture reintroduces this global pointer design.

## Decision

**B3 is not promoted.** Route weight 0.05 is the least-bad diagnostic setting, not a successful model. The research focus moves to B4's fact-segmented matcher and Candidate C's explicit key/value memory, each with clearly separated claims and evaluation protocols.
