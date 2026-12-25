# Top-30 Retrieval Matrix Postmortem v1

**Status:** completed diagnostic; no candidate promoted.
**Source run:** GitHub Actions run 49098941511
**Aggregate artifact:** top30-retrieval-matrix-aggregate
**Protocol:** 30 candidates, seeds 17/29/43, 400 updates per seed, batch size 16, common context 512.

## 1. Verified execution

- Matrix jobs: 30/30 completed successfully.
- Contract job: completed successfully.
- Aggregate artifact: present; 30 candidate reports accepted.
- Dataset manifest hashes were consistent across all candidates within each seed.
- Implementation census: 30/30 candidates instantiated, 30/30 CPU forward-shape smoke tests passed, 30/30 compiler parameter counts exactly matched actual trainable parameter counts.
- Registry validation: success.
- These are execution and implementation checks, not capability evidence.

## 2. Retrieval results

Scores below are means across the three seeds. Each seed has 24 examples in each OOD split, so each aggregate mean is based on 72 predictions per candidate.

| Metric | Best candidate | Best score | Mean across 30 candidates |
|---|---|---:|---:|
| Assignment OOD | HIE-007 | 2.78% | 0.46% |
| Key OOD | HIE-005 | 1.39% | 0.09% |
| Format OOD | EPI-007 | 2.78% | 0.28% |
| Unknown OOD | TRA-010 | 63.89% | 41.34% |

No candidate is consistently strong across the four objectives. The Pareto front is descriptive only and must not be interpreted as an AGI or general architecture ranking.

### Representative training/evaluation behavior

HIE-005 reached training exact match of 48/48, 48/48, and 46/48 across seeds 17, 29, and 43. Its corresponding OOD exact matches were:
- Assignment: 1/24, 0/24, 0/24.
- Key: 0/24, 1/24, 0/24.
- Format: 0/24, 0/24, 0/24.
- Unknown: 11/24, 7/24, 10/24.

This is strong evidence of memorization of the tiny training set without transfer to the current OOD splits. It is not evidence that HIE-005 is the best retrieval architecture.

## 3. Benchmark interpretation defects to correct

The matrix is useful as a first failure signal, but its OOD splits are not yet cleanly isolated:

1. **Assignment OOD also changes the value vocabulary.** The training bank uses VALUE_POOL slice [0:8], while assignment OOD uses [8:16]. The test therefore combines new key-value assignments with unseen values. It does not isolate assignment remapping.
2. **Key OOD changes the entire key prefix.** Training keys use K### and key OOD uses U###. This tests unseen prefix plus unseen identifiers, not only compositional generalization to unseen key IDs.
3. **Format OOD is a fully held-out serialization.** Training uses the canonical F:...;Q=... form; evaluation uses FACTS[...] QUERY[...]. This is a valid strict zero-shot format test, but it should be reported separately from semantic retrieval.
4. **Unknown OOD contains only unknown examples.** An always-return-UNKNOWN baseline scores 100% exact match on this split and 0% on answerable splits. TRA-010's 63.89% unknown score is below this trivial baseline. Unknown-only exact match is not a sufficient unknown-detection metric.
5. **Each OOD split is small.** There are 24 examples per seed and 72 across the paired seeds. Report confidence intervals and per-fact-count results before drawing fine-grained ranking conclusions.
6. **Training set is tiny relative to repeated updates.** Each seed has 24 answerable plus 24 unknown training examples. 400 updates at batch size 16 correspond to 6,400 sampled example presentations, about 133 presentations per unique training example on average. Near-perfect training fit with near-zero OOD exact match is consistent with overfitting.

## 4. Revised benchmark v2 contract

Build a v2 dataset and evaluation protocol with independent factors:

- **Assignment generalization:** retain the same key vocabulary and value vocabulary in train and test; hold out key-value pairings, not entire value subsets. Keep a separate strict unseen-value split if that capability is also required.
- **Key generalization:** split unseen numeric identifiers with the same known prefix from a separate unseen-prefix condition. Report both independently.
- **Format generalization:** keep canonical-format semantic retrieval as the primary metric; retain alternate-format zero-shot as a separate robustness metric.
- **Unknown detection:** mix answerable and unanswerable cases in every relevant test stratum. Report AUROC/AUPRC, false-accept rate, false-unknown rate, precision, recall, and joint exact match at a threshold fixed on validation data.
- **Controls:** include always-UNKNOWN, simple position/byte-copy baselines, and a symbolic oracle. The oracle must score 100%; the constant baseline establishes the abstention floor.
- **Scale:** increase unique training examples substantially, maintain independent train/validation/test manifests, and publish per-fact-count scores for 4/8/12/16/24/32 facts.
- **Uncertainty:** use paired seeds and confidence intervals; avoid ranking candidates when differences are within sampling noise.
- **Fusion comparison:** evaluate F0, F1, and F2 as a separate matched-parameter experiment. The current Top-30 matrix trains the 30 base candidates only; it does not train or score the F1/F2 wrapper.

## 5. Promotion decision

- Keep all Top-30 candidates unpromoted.
- Keep PR #46 open as Draft.
- Do not select HIE-005 solely from its G3 rank or Pareto front.
- The next decision gate is a corrected retrieval benchmark plus a trained F0/F1/F2 comparison. Natural Chinese, English, code, and math evaluation remains a later, separate gate.

## 6. Reproducibility references

- Matrix workflow run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/49098941511
- Implementation census run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/49099324905
- Registry validation run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/49099324917
- PR #46: https://github.com/qingjian0/AGI-Foundatio/pull/46
