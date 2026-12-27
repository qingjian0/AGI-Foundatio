# UAGI-018 — Trainable causal-identifiability capability pilot

**Status:** executable matched-budget pilot validated in CI; cross-run fingerprint comparison in progress.nding CI.  
**Research question:** does supervised training on the UAGI-017 task produce measurable held-out causal-identifiability behavior in Candidate A or B, beyond a one-step pipeline smoke test?

## 1. Why this stage exists

UAGI-017 demonstrated that an explicit maximum-predicted-disagreement rule can select a randomized intervention in a supplied pair of synthetic causal worlds. That rule is external Python logic. It does not show that either Foundation model learned to reason about observational equivalence, select interventions, or abstain.

The prior cognitive-task integration added prompt/target examples, but CI only trained for one optimization step. Its OOD exact match was 0.0. UAGI-018 therefore isolates this task family and runs actual supervised updates before evaluating held-out examples.

## 2. Protocol

For each candidate and seed:
1. Build a deterministic training split and a disjoint held-out split.
2. Train only on the causal-identifiability task family with teacher-forced byte-level cross-entropy.
3. Evaluate the untrained initialization and trained checkpoint on the held-out split.
4. Evaluate each of the five scenario types separately.
5. Report exact match, macro-scenario accuracy, target NLL, abstention accuracy, false-attribution rate, selective coverage, and selective accuracy.
6. Repeat with identical seeds, examples, batch sizes, learning rates, and optimizer steps for Candidate A and B.

The five balanced scenario families are observational equivalence, discriminating intervention, randomized effect, no detectable effect, and uncertain effect. The held-out split changes variable names and decision threshold. This is a narrow symbol/threshold transfer test, not an unseen causal-graph benchmark.

## 3. Metrics

- **Exact match:** exact completion accuracy across all examples.
- **Macro-scenario accuracy:** unweighted average of the five scenario accuracies.
- **Abstention accuracy:** fraction of cases requiring abstention for which the model outputs ABSTAIN.
- **False-attribution rate:** fraction of abstention-required cases on which the model outputs a causal/action label.
- **Selective coverage:** fraction of all examples on which the model does not abstain.
- **Selective accuracy:** exact accuracy among non-abstaining outputs.
- **Target NLL:** teacher-forced mean cross-entropy over target bytes including the newline stop token.

Seed means, sample standard deviations, and descriptive 95% normal-approximation intervals are reported. With few seeds, these intervals are descriptive and are not population guarantees.

## 4. Falsification and interpretation

A lower training NLL without improved held-out exact match is not a capability gain. High overall accuracy with a high false-attribution rate is not safe causal reasoning. Strong abstention alone is not sufficient either: the model must also identify cases where the supplied evidence supports a randomized effect or a discriminating intervention.

Candidate A and B remain alternative exact 129,600-parameter models. The 129,600,000 Extended target is not involved in this pilot. No new trainable heads or parameters are introduced.

Passing this pilot establishes only performance on the declared task family. A follow-up needs different structural causal models, unseen intervention menus, noisy estimates, incomplete hypothesis sets, intervention non-compliance, and comparisons with symbolic and random baselines before stronger claims are warranted.


## 5. Trivial abstention control

The report includes an **always-ABSTAIN baseline**. It should achieve zero false-attribution rate on abstention-required cases, but it also has zero selective coverage and fails all cases that require a positive decision. A candidate model must be compared against this baseline: a low false-attribution rate is not sufficient if the model simply refuses every task.

The CI pilot uses two seeds, 80 update steps, a batch size of 4, and 27 examples per split (about 12 training exposures per example). This is a still-small but substantive supervised pilot; it is not a substitute for the larger default protocol (three seeds, 60 steps, and 90 examples per split) or a preregistered capability evaluation.


## 6. Constrained-label diagnostic

The evaluator now reports two decoding paths for the same trained model:

- **Free generation:** greedily generate arbitrary bytes until newline or the byte limit, then require an exact label match.
- **Constrained label scoring:** score the four legal labels (ABSTAIN, RANDOMIZE, EFFECT, NO_EFFECT) by their teacher-forced conditional byte-sequence NLL and choose the lowest-NLL label.

This separates two failure modes. If constrained scoring succeeds while free generation fails, the model may have learned a useful ranking but its unconstrained decoding is poor. If both fail, evidence for a learned decision boundary is weaker. Constrained scoring is a diagnostic, not evidence that the model can freely produce or use the answer in an open-ended setting; its label set is supplied externally.

Both decoding metrics retain per-scenario accuracy and false-attribution reporting. The new path adds no trainable parameters.


## 7. Measured constrained-label result

GitHub Actions run #170 executed the UAGI-018 pilot with two seeds (17, 29), 80 optimizer steps, batch size 4, and 27 examples per split. Both candidates retained exactly 129,600 trainable scalars. The detailed JSON is stored in the [uagi-018-capability-report Actions artifact](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48130085270).

| Evaluation path | Candidate | Exact match | Macro-scenario accuracy | Abstention accuracy | False-attribution rate | Selective coverage |
|---|---|---:|---:|---:|---:|---:|
| Free generation | A | 0.0% | 0.0% | 0.0% | 100% | 100% |
| Free generation | B | 0.0% | 0.0% | 0.0% | 100% | 100% |
| Constrained label scoring | A | 11.1% | 20.0% | 0.0% | 100% | 100% |
| Constrained label scoring | B | 27.8% | 30.0% | 50.0% | 50% | 50% |
| Always-ABSTAIN baseline | — | 44.4% | 40.0% | 100% | 0.0% | 0.0% |

The always-ABSTAIN baseline is correct on the two abstention-required scenario families and wrong on the three scenarios requiring an affirmative decision. Candidate B's constrained scores are mixed across seeds:
- Seed 17 correctly abstains on both observational-equivalence and uncertain-effect cases (100% abstention accuracy, zero false attribution) but misses the three affirmative scenarios.
- Seed 29 does not abstain on the abstention-required cases and remains incorrect on all five scenario families.
- Candidate A chooses the randomized-effect label for every scenario under constrained scoring, producing 100% accuracy only on that one scenario and 0% elsewhere.

Mean target NLL fell from 5.57 to 5.01 for Candidate A and from 5.62 to 2.66 for Candidate B. This shows improved target-byte likelihood, especially for B, but it does **not** translate into robust task decisions. Free generation remained at 0% exact match for both models. Constrained selection reveals a seed-specific partial signal in Candidate B, but its mean exact match and macro-scenario accuracy remain below the trivial always-ABSTAIN baseline, with a 50% false-attribution rate.

**Conclusion:** UAGI-018 does not demonstrate a learned causal-identifiability capability in either Foundation candidate. Candidate B shows a promising but unstable partial signal under supplied-label scoring; it is not sufficient to promote Candidate B or to claim improvement in AGI capability. More training steps alone are not the next justified move. The next research focus is task representation and objective design: test whether label-invariant decision features, balanced loss weighting, and explicit selective-risk objectives improve held-out scenario discrimination, while retaining matched compute and the always-abstain control.

These results use two seeds and a small fixed synthetic split; they are diagnostic evidence only, not statistically stable population estimates.


## 8. Re-run and reproducibility check

The newer fully validated run #172 used the same source code and training configuration as run #170; only test-file import ordering changed between those code snapshots. Its [Actions report artifact](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48130197116) gives:

| Evaluation path | Candidate | Exact match | Macro-scenario accuracy | Abstention accuracy | False-attribution rate | Selective coverage |
|---|---|---:|---:|---:|---:|---:|
| Free generation | A | 0.0% | 0.0% | 0.0% | 100% | 100% |
| Free generation | B | 0.0% | 0.0% | 0.0% | 100% | 100% |
| Constrained label scoring | A | 27.8% | 30.0% | 62.5% | 37.5% | 33.3% |
| Constrained label scoring | B | 27.8% | 30.0% | 50.0% | 50.0% | 50.0% |
| Always-ABSTAIN baseline | — | 44.4% | 40.0% | 100% | 0.0% | 0.0% |

Candidate A's latest per-seed forced-choice results were 44.4% exact match / 100% abstention accuracy on seed 17 and 11.1% / 25% on seed 29. Candidate B had 44.4% / 100% on seed 17 and 11.1% / 0% on seed 29. Neither candidate exceeded the constant-abstention baseline on exact or macro accuracy. Both remained at zero under free generation.

**Important reproducibility warning:** run #170 and run #172 used the same model, trainer, task generator, seed list, and optimization budget, yet Candidate A's seed-17 constrained result differed (11.1% vs 44.4%). Candidate B's results matched across these runs. This indicates sensitivity to execution/numerical details or a latent nondeterminism in Candidate A's decision ranking. The two-seed results must therefore be treated as diagnostic only; deterministic CPU settings and repeated-seed verification are required before drawing even a candidate-comparison conclusion.

The newer run #172 passed 106 tests, UAGI-012–018 benchmarks, both model training smoke paths, task-training smoke, multi-seed orchestration smoke, artifact upload, and Ruff. One PyTorch environment warning remains because NumPy is not installed in the minimal CI environment.

**Current conclusion remains negative:** the models have not demonstrated robust causal-identifiability capability. The forced-choice signal is unstable, below the always-abstain exact/macro baseline, and has nonzero false attribution. The next stage must first make the evaluation deterministic, then test better-balanced task/objective designs. Do not promote either architecture or claim AGI capability based on these results.


## 9. Deterministic execution gate

The pilot now explicitly sets the PyTorch CPU thread count (default one) and enables deterministic-algorithm mode. The report records the PyTorch version, CPU thread count, and deterministic-algorithm setting. A regression test repeats the same one-seed Candidate A experiment twice and requires identical held-out NLL, exact-match, and constrained per-scenario results.

The previous cross-run difference in Candidate A seed 17 is treated as a reproducibility defect until the repeated-seed guard and the pinned CI run demonstrate stability. A passing unit test is only the first gate; the full CI report must still be checked for matching seed-level outputs.


## 10. Pinned deterministic rerun

GitHub Actions run #176 used `cpu_threads=1` and PyTorch deterministic-algorithm mode. The run passed **109 tests**, UAGI-012–018, both model training smoke paths, cognitive-task smoke, multi-seed orchestration smoke, artifact upload, and Ruff. The detailed report is available in the [run #176 Actions artifact](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48131667104).

The pinned run reproduced the same two-seed decision results seen in run #170:

| Evaluation path | Candidate | Exact match | Macro-scenario accuracy | Abstention accuracy | False-attribution rate | Selective coverage |
|---|---|---:|---:|---:|---:|---:|
| Free generation | A | 0.0% | 0.0% | 0.0% | 100% | 100% |
| Free generation | B | 0.0% | 0.0% | 0.0% | 100% | 100% |
| Constrained label scoring | A | 11.1% | 20.0% | 0.0% | 100% | 100% |
| Constrained label scoring | B | 27.8% | 30.0% | 50.0% | 50% | 50% |
| Always-ABSTAIN control | — | 44.4% | 40.0% | 100% | 0.0% | 0.0% |

Candidate A still predicts EFFECT under constrained scoring for all five scenarios in both seeds. Candidate B seed 17 abstains correctly on observational-equivalence and uncertain-effect cases but misses affirmative cases; seed 29 predicts the randomized-effect label and fails both abstention-required cases. Their constrained results remain below the always-ABSTAIN baseline in exact and macro accuracy.

The pinned run matching #170 supports the interpretation that the #172 Candidate A seed-17 divergence was execution-sensitive and is controlled by pinning CPU threading/deterministic algorithms in this pilot. The repeated-run regression test also passes. A separate CI execution with the exact same pinned configuration is still required to establish cross-run reproducibility; one pinned run alone is not a broad guarantee.

The main capability conclusion remains unchanged: **neither candidate demonstrates robust causal-identifiability capability.** Candidate B's lower target NLL reflects better byte-sequence fitting, not sufficient causal decision performance.

## 11. Cross-run numerical sensitivity persists

A further comparison of three pinned runs (#175, #176, #177) shows that the repeated-in-process test is not sufficient to guarantee cross-run reproducibility:

| Run | CPU threads | Deterministic algorithms | Candidate A forced exact match | Candidate A seed-17 forced exact | Candidate B forced exact match |
|---|---:|---|---:|---:|---:|
| #175 | 1 | enabled | 27.8% | 44.4% | 27.8% |
| #176 | 1 | enabled | 11.1% | 11.1% | 27.8% |
| #177 | 1 | enabled | 27.8% | 44.4% | 27.8% |

All three reports used the same Candidate A/B source blobs, same UAGI-018 script, PyTorch 2.15.0+cpu, same two seeds, and same 80-step/batch-4/27-example protocol. Candidate B's per-seed results were unchanged across all three reports; Candidate A's seed-17 label ranking changed between runs #175/#177 and #176.

This demonstrates that one CPU thread and PyTorch deterministic-algorithm mode stabilize the repeated-seed test within one process, but do not yet guarantee bitwise or decision-level reproducibility across separate hosted runners. The cause remains unresolved. Importantly, the #182 margin diagnostics do **not** support the initial near-tie hypothesis: Candidate A's OOD best-vs-runner-up margins were all comfortably above 1e-3 nats (mean 2.96, minimum across the two seed summaries 0.91; near-tie fraction 0%). Thus, a simple tiny decision-margin explanation is not supported by the available report.

**Required follow-up before architecture selection:**
1. Record exact parameter fingerprints immediately after initialization, after the first optimizer step, and after final training.
2. Record the per-step training-loss trace so the first point of divergence can be localized.
3. Compare raw candidate-label score vectors on the same held-out examples across independent runners.
4. Do not use these two-seed scores to rank Candidate A and B until the discrepancy is explained and reproducibility is demonstrated.

The repeated-in-process regression remains useful and passes, but it must not be presented as proof of cross-run determinism.


## 12. Score-margin evidence and divergence localization

The #182 artifact records the execution environment as Python 3.11.18, PyTorch 2.15.0+cpu, x86_64, AVX2, four visible CPUs, one intra-op thread, four inter-op threads, deterministic algorithms enabled, and float32 matmul precision set to highest. The processor model string is unavailable in this hosted environment.

The measured Candidate A OOD constrained-label margins were mean 2.96 nats, median 2.11 nats, and minimum 1.91 nats when aggregated across seeds; the smallest per-seed minimum was 0.91 nats. Candidate B's aggregate mean margin was 1.78 nats. Neither candidate had any OOD example with a best-vs-runner-up margin below 1e-3 nats. Candidate A's cross-run decision change therefore cannot currently be attributed to near-tied candidate scores.

The #182 outcome (two seeds, 27 OOD examples per seed) was:
- Candidate A: constrained exact match 27.8%, macro-scenario accuracy 30.0%, false-attribution rate 37.5%, selective coverage 33.3%.
- Candidate B: constrained exact match 27.8%, macro-scenario accuracy 30.0%, false-attribution rate 50.0%, selective coverage 50.0%.
- Always-ABSTAIN control: exact match 44.4%, macro-scenario accuracy 40.0%, false-attribution rate 0%, selective coverage 0%.

Both models still underperform the conservative control on exact and macro accuracy. Free generation remains 0% exact match for both. No capability claim is warranted.

To localize the unexplained #176 divergence, the pilot now stores SHA-256 fingerprints of model parameters after initialization, after the first optimizer step, and after final training, plus the complete per-step training-loss trace. The repeated-seed regression now asserts equality of all three fingerprints and the loss trace. These measurements will distinguish initialization drift from optimizer/training drift before any explanation is accepted.


## 13. Run #186: first recorded parameter and loss fingerprints

GitHub Actions run [#186](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48147274348) completed successfully on commit `81ab91819f81bcea42cc04185c5e4a94efa8d19e`: tests, UAGI-018 pilot, detailed artifact upload, and Ruff all passed. The artifact now includes, for each candidate/seed, SHA-256 hashes after initialization, after the first optimizer step, and after final training, plus all 80 pre-update batch-loss values.

The first independent-run fingerprint reference is:

| Candidate | Seed | Initialization SHA-256 | After step 1 SHA-256 | Final SHA-256 |
|---|---:|---|---|---|
| A | 17 | `6ef259520cbbc9311e977c819af91b48b7899ef774cf2d6d6698728f3247ec56` | `98b906e596d6d5d74e06d358463a4e1df50dd59842d7728df7df6f63652d960a` | `db578baccd30ebe21608c7a69335655f42c02b0107b01c113e903a20e577fe20` |
| A | 29 | `b857ec1c9f3cd5506405c62e3b514dbe6f7de3362567864e4ea788fcbfdc2771` | `6b309e5ab91be0f411b97f77ace4d05f4592a3b64dbe852c085198183d127167` | `e4aafc608ff3c2b95275ce91bca757f51e79ab2b0364a21720e7f7ab435f2135` |
| B | 17 | `1f50fc3f2a35d8969de4183f213e8cc61876304c65f9cf0c0b4cafe743b9cf02` | `eb39868c18cd7b9ce47c39614aa9ae023d389e519acea028e617a749ea0b0030` | `2b9f3976b9e7d4858e2834ac239d581f14e0e036629d2e22edc0545828fb7274` |
| B | 29 | `9161c0295be370ab89b61dcabb66e2ebd8e53011cb82bbcd4a33bc99cc551175` | `8a1536b93c06bdb012d98cd7c4689d662220214b1786b870f036b4fafcf3cb3c` | `bb0c21ca27e4ac4f07ae05218c5fcf2cc6884b2170ca90b1f8ed73aff9fff2b6` |

This report is the baseline for a second independent CI execution. Matching initialization hashes would establish that model construction and seeded initialization agree; matching first-step hashes would additionally support identical first-batch/gradient/optimizer behavior; matching final hashes and full loss traces would establish bitwise equality of the recorded training path. If hashes diverge, the first differing checkpoint narrows the stage but does not by itself identify the root cause.

Run #186's environment reports PyTorch 2.15.0+cpu, Python 3.11.18, x86_64, AVX512, four visible CPUs, one intra-op thread, two inter-op threads, deterministic algorithms enabled, and highest float32 matmul precision. This differs from the earlier #182 runner's reported AVX2/four inter-op threads, so environment matching must be considered in the cross-run comparison.

The capability outcome remains negative. Run #186 reports Candidate A and B constrained OOD exact match of 11.1% each, macro-scenario accuracy 20.0% each, and false-attribution rate 100% each; the always-ABSTAIN baseline remains at 44.4% exact match, 40.0% macro accuracy, and zero false attribution. Free-generation exact match remains 0% for both candidates. No candidate is selected.


## 14. Run #187: independent fingerprint comparison

GitHub Actions run [#187](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48212999279) completed successfully on commit `8a75e9d50debe18f547a4e11fe5017e6ea0fe92f`. Tests, UAGI-012–018 benchmarks, the matched-budget pilot, report artifact upload, smoke paths, and Ruff passed. The run used the same declared pilot protocol and seeds as #186: PyTorch 2.15.0+cpu, Python 3.11.18, x86_64, AVX512, one intra-op thread, two inter-op threads, deterministic algorithms enabled, highest float32 matmul precision.

### First divergence by checkpoint

| Candidate | Seed | Init hash vs #186 | First-step hash vs #186 | Final hash vs #186 |
|---|---:|---|---|---|
| A | 17 | **MATCH** | DIFFER | DIFFER |
| A | 29 | **MATCH** | DIFFER | DIFFER |
| B | 17 | DIFFER | DIFFER | DIFFER |
| B | 29 | DIFFER | DIFFER | DIFFER |

For Candidate A, both initialization hashes match #186 exactly, but both first-step hashes differ. This localizes the observed divergence to after model initialization and no later than the first optimizer update. The current instrumentation does not distinguish first minibatch identity, forward/backward numerical behavior, gradient clipping, or optimizer update as the specific cause. Candidate B already differs at initialization, so its divergence begins earlier in the recorded path.

The runner metadata is not identical to #186's predecessor #182: #187 reports AVX512 and two inter-op threads, while #182 reported AVX2 and four inter-op threads. This is a plausible environment confounder, not a demonstrated root cause. Deterministic-algorithm mode alone does not establish cross-machine bitwise reproducibility.

### #187 capability outcome

| Evaluation path | Candidate | Exact match | Macro-scenario accuracy | False-attribution rate | Selective coverage |
|---|---|---:|---:|---:|---:|
| Free generation | A | 0.0% | 0.0% | 100% | 100% |
| Free generation | B | 0.0% | 0.0% | 100% | 100% |
| Constrained label scoring | A | 27.8% | 30.0% | 50.0% | 50.0% |
| Constrained label scoring | B | 27.8% | 30.0% | 50.0% | 50.0% |
| Always-ABSTAIN control | — | 44.4% | 40.0% | 0.0% | 0.0% |

Per seed, both candidates scored 44.4% exact / 40.0% macro / 0% false attribution on seed 17, and 11.1% exact / 20.0% macro / 100% false attribution on seed 29. These aggregate to 27.8% exact and 30.0% macro, below the always-ABSTAIN control. Free generation remains at 0% exact match and 100% false attribution.

The #187 result is not a stable replication of #186's constrained-label outcome (11.1% exact and 20.0% macro for both candidates). It confirms cross-run instability rather than resolving it. Candidate A's initialization match but first-step mismatch is the strongest current localization evidence; Candidate B's initialization mismatch requires a separate explanation. No near-tie explanation is supported by the #182 margin evidence.

### Next reproducibility experiment

1. Capture and compare the exact sampled first minibatch IDs, per-example first-step losses, gradient norms before/after clipping, and optimizer-state hashes.
2. Add a CPU-environment fingerprint (PyTorch build, CPU capability, thread settings, relevant backend flags) to every report.
3. Where possible, run paired independent jobs on the same runner class and paired jobs on different runner classes; do not attribute the effect to AVX512/AVX2 without this controlled comparison.
4. Preserve both raw sequence NLL and length-normalized label score as separate diagnostics. Length normalization is not a substitute for sequence probability and must not silently replace the primary scoring rule.
5. Keep candidate selection blocked until independent-run decision behavior is explained.

The #187 run passes the software validation pipeline, but the scientific result remains negative: neither 129,600-parameter candidate demonstrates robust causal-identifiability capability, and neither beats the conservative baseline on exact or macro accuracy.


## 15. UAGI-018 first-update divergence instrumentation

After #187 localized Candidate A's cross-run difference to the interval between identical initialization and the first optimizer update, the pilot now records additional first-step evidence:

- Exact indices of the first sampled training minibatch.
- Per-example loss values for that minibatch.
- Global gradient norm returned by gradient clipping (the pre-clipping norm).
- SHA-256 of AdamW optimizer state immediately after the first update.
- Explicit PyTorch intra-op and inter-op thread metadata (in addition to the existing CPU capability and backend fields).

The training sampler now samples integer indices and materializes the same examples by those indices. This preserves the `random.Random(seed + 31337).choices(..., k=batch_size)` sampling semantics while making the sampled batch directly comparable across independent reports. Same-seed regression tests now require equality of the batch indices, per-example losses, pre-clip gradient norm, optimizer-state fingerprint, parameter fingerprints, and full training-loss trace.

The next CI report will be used to compare #186/#187 with the richer trace where possible. Existing reports cannot retroactively supply first-batch indices or optimizer-state hashes. If Candidate A's initialization remains identical but its batch indices differ, the sampling path is implicated; if indices match but per-example losses differ, the divergence is in forward computation; if losses match but gradient/optimizer fingerprints differ, backward/clip/update becomes the focus. These are diagnostic decision rules, not assumptions about the outcome.

A length-normalized candidate score is not being substituted for the primary conditional sequence NLL: raw byte-sequence NLL remains the probability-based forced-choice rule, while any normalized score must be reported separately as a diagnostic because it changes the scoring objective.


## 16. Run #188: exact replay confirmed, anomalous #187 remains unexplained

GitHub Actions [run #188](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48214098803) passed the full validation pipeline on commit `c8da767b5a1eb7e3746956543a2e4e57f428c43d`. Tests, all research benchmarks, UAGI-018, artifact upload, training smoke paths, orchestration smoke, and Ruff passed.

The #188 report was downloaded and compared programmatically against the #186 report. For all four candidate/seed combinations (A/17, A/29, B/17, B/29), the initialization parameter fingerprint, first-step parameter fingerprint, final parameter fingerprint, and all 80 training-loss values are **exactly identical**. #188 therefore provides a bitwise independent replay of #186's recorded training path.

The #187 report was also re-downloaded and checked. Its visible environment fields match #186 for CPU capability (AVX512), CPU count (4), intra-op threads (1), inter-op threads (2), PyTorch 2.15.0+cpu, deterministic algorithms, matmul precision, and MKLDNN flags. Yet #187 differs for Candidate A after initialization and for Candidate B already at initialization. #188 changes inter-op threads to 4 and nevertheless exactly matches #186. This evidence rules out a simple explanation based only on the recorded inter-op thread count and shows that the recorded environment metadata is insufficient to identify the #187 anomaly. The hidden runner/host-level cause remains unresolved.

### #188 diagnostic detail

The first sampled batch indices are identical by seed across candidates: seed 17 uses `[22, 2, 2, 17]`; seed 29 uses `[24, 12, 26, 20]`. Candidate A's pre-clipping first-step gradient norms are extremely large: 516,701,568 for seed 17 and 20,270,409,728 for seed 29. Candidate B's corresponding norms are 253.59 and 3,312.19. The optimizer clips to max norm 1.0, but these raw magnitudes indicate a severe optimization-scale disparity that should be investigated before increasing the training budget.

The #188 OOD outcome exactly matches #186: Candidate A constrained exact 11.1%, macro 20.0%, false attribution 100%; Candidate B constrained exact 27.8%, macro 30.0%, false attribution 50%; both free-generation exact match 0%. The always-ABSTAIN control remains 44.4% exact, 40.0% macro, and 0% false attribution. Neither candidate beats the conservative baseline.

### Follow-up instrumentation

The next code revision adds per-parameter initialization SHA-256 values and the complete per-step pre-clipping gradient-norm trace. This will determine whether a future Candidate B initialization mismatch is localized to its orthogonally initialized recurrent tensor or another tensor, and whether Candidate A's very large first-step gradients persist or vary over training. This is evidence gathering; it does not yet justify changing the initializer or optimizer.

The scientific conclusion remains negative. Exact replay of #186/#188 establishes reproducibility for those two runs, not a guarantee across all hosted runners. The #187 discrepancy remains an unresolved anomaly, and neither candidate demonstrates robust causal-identifiability capability.


## 17. Runs #149/#150: per-tensor initialization and gradient-norm trace

The expanded diagnostics passed in both [run #149](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48214944368) and [run #150](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48215001721). Both runs have identical per-tensor initialization hashes, first-batch indices, first-step losses, gradient-norm traces, optimizer-state fingerprints, parameter fingerprints, and 80-step loss traces for every candidate/seed. This confirms reproducibility within this second observed execution cluster.

However, #149/#150 reproduce the #187 cluster rather than the #186/#188 cluster: Candidate A seed 17 has 44.4% constrained exact match rather than 11.1%. Candidate B's seed-level headline scores happen to match #186/#188 (44.4% on seed 17 and 11.1% on seed 29), but its initialization and training fingerprints differ. More generally, full parameter/training fingerprints differ between the two clusters even where headline metrics coincide. Thus two exact-replay clusters now exist, and one isolated run is not enough to establish a universal deterministic path.

### Per-tensor hashes

The new report records separate initialization hashes for each named tensor. Candidate A tensors are `embedding.weight`, `recurrent_down`, and `recurrent_up`. Candidate B tensors are `embedding.weight`, `recurrent`, `query`, and `key`. Candidate B's `recurrent` tensor is initialized with `nn.init.orthogonal_` (QR-based orthogonal initialization); the other tensors use normal or Xavier initialization. This makes the orthogonal initializer a concrete candidate for targeted testing, but the available old reports do not contain per-tensor hashes, so it is not yet proven to be the tensor responsible for the #186/#187 difference.

### Gradient-norm findings in #150

The report records the pre-clipping global gradient norm for every optimizer step. Summary:

| Candidate / seed | Median norm | Maximum norm | Steps above 1,000 | Steps above 1,000,000 |
|---|---:|---:|---:|---:|
| A / 17 | 6,698.72 | 586,958,592 | 53/80 | 17/80 |
| A / 29 | 1,198.60 | 46,556,164,096 | 40/80 | 20/80 |
| B / 17 | 2.97 | 455.31 | 0/80 | 0/80 |
| B / 29 | 3.19 | 7,590.46 | 1/80 | 0/80 |

Candidate A therefore has a substantial gradient-scale problem under this protocol: all 80 steps exceed the clipping threshold of 1 for both seeds, and many exceed it by several orders of magnitude. Candidate B is materially better scaled, though it also clips frequently and has an occasional large spike. This is a strong measured optimization-stability signal, not proof that gradient scale alone explains the OOD decision changes.

#149/#150 headline metrics: both candidates have 27.8% constrained OOD exact match, 30.0% macro accuracy, and 50% false-attribution rate; free-generation exact match remains 0%. Both remain below always-ABSTAIN (44.4% exact, 40.0% macro, 0% false attribution). Neither is selected.

### Next controlled ablation (UAGI-019)

Keep the 129,600-parameter budget and task/evaluation protocol fixed. Compare the current initialization against predeclared recurrent-gain variants for Candidate A and scaled orthogonal recurrent initialization for Candidate B. Record spectral/operator norms, per-step gradient norms, clipping frequency, and OOD metrics. Run the same seeds and multiple independent CI executions. Treat each initialization change as a training ablation, not as an architecture upgrade, and do not select a variant on training loss alone.


## 18. UAGI-019: controlled recurrent-gain ablation protocol

UAGI-019 introduces a matched-seed initialization-scale experiment while keeping each candidate at exactly 129,600 trainable scalars. It changes only the magnitude of an existing recurrent tensor; it does not change tensor shapes, add parameters, change the task split, or select a candidate architecture.

Predeclared variants:

| Candidate | Variant | Intervention |
|---|---|---|
| A | baseline | Existing Xavier initialization unchanged |
| A | recurrent_up × 0.1 | Multiply the initialized `recurrent_up` tensor by 0.1 |
| A | recurrent_up × 0.01 | Multiply the initialized `recurrent_up` tensor by 0.01 |
| B | baseline | Existing orthogonal recurrent initialization unchanged |
| B | recurrent × 0.5 | Multiply the initialized `recurrent` tensor by 0.5 |
| B | recurrent × 0.1 | Multiply the initialized `recurrent` tensor by 0.1 |

The script records effective recurrent-operator spectral norm, complete pre-clipping gradient-norm trace, clipping frequency, training trace, initialization fingerprints, and OOD metrics. Candidate A's effective recurrent operator is `recurrent_up @ recurrent_down`; candidate B's is `recurrent`. The experiment runs seeds 17 and 29, 40 optimizer steps per variant, batch size 4, and 27 examples per split. CI uploads a separate `uagi-019-recurrent-gain-report` artifact.

The ablation is explicitly diagnostic. Reduced gradient norms or improved training NLL alone do not qualify as capability improvement. The selection criteria remain held-out OOD exact match, macro-scenario accuracy, false-attribution rate, and selective coverage against the always-ABSTAIN baseline. A variant is not selected from only two seeds or one CI run; follow-up replication and broader held-out tasks are required. All variants retain the exact 129,600-scalar budget. Extended AGI remains a separate 129,600,000-scalar target budget and is not implemented by this experiment.
