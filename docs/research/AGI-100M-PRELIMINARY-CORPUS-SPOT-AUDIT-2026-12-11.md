# AGI-100M Preliminary Corpus Spot Audit — 2026-12-11

## Scope and method

This is a qualitative spot audit of the exported stratified sample from corpus workflow Run 48709244802. It is not the complete 711-record human audit and does not replace the pending weighted evaluation.

Reviewed:
- All 8 records in the `zh|code` stratum (the entire stratum population is 8).
- All 50 records in the `mixed|general` stratum (population 87; each sampled row has expansion weight 1.74).
- The first 320–450 characters of records were used for this preliminary content/domain triage.

## Findings

### 1. The entire `zh|code` stratum is mislabeled

All 8 of 8 records are not source-code documents. They cover:
- Euclidean algorithm / greatest common divisor.
- In-place algorithms.
- Topological sorting.
- Euclidean division.
- Star Wars chronology.
- Hydrogen chemistry.
- Baidu Maps.
- Golden ratio.

Several are mathematical or computer-science encyclopedia articles, but none is a code sample or programming tutorial. This is a complete census of the 8-record stratum, not a statistical estimate.

The current `classify_text()` uses a small keyword list and labels a document as code when at least two markers such as `def `, `import `, `return `, `function `, or `=>` occur. Incidental mentions or embedded snippets can therefore override the document's actual topic.

### 2. Adult-industry content is present in `mixed|general`

At least 18 of the 50 sampled records are focused on adult-industry performers, adult-video filmographies, or adult-game voice work. The stratum population is 87 records.

Using the sample expansion weight of 1.74 gives a provisional estimate of approximately 31 such records in the stratum. This estimate is specific to this stratum and should not be generalized to the whole corpus.

This content was not removed by the current text-quality score or the email/private-IP/credential regex screen. The corpus currently has no dedicated adult-content label or exclusion stage.

### 3. Other small-stratum checks

- `other|math`: 2/2 records are mathematical/proof-oriented material.
- `other|science`: 1/1 record is about a nuclear research institute.
- `zh|code`: 8/8 are false-positive code labels, as detailed above.

## Interpretation

The corpus pipeline is technically functioning, but its domain labels are not yet reliable enough to drive training-mixture proportions. The automated score is based on length, printability, alphanumeric ratio, character diversity, and repeated-character runs; it is not a semantic quality or safety classifier.

The audit sample also shows that a high score can coexist with an incorrect domain label or unsuitable subject matter. A separate human review and semantic classifier are necessary before using category counts as training targets.

## Required corrections before corpus freeze

1. Replace the current two-keyword code heuristic with a high-precision code detector and a separate computer-science/algorithm category.
2. Add a distinct adult-content detection and review/exclusion label; do not overload the `general` category.
3. Complete the remaining human audit sample and compute expansion-weighted language/domain confusion matrices.
4. Recompute category proportions after relabeling and filtering.
5. Keep the existing source-rights, privacy, and benchmark-contamination release gates unchanged.

## Limitations

- This review covers only selected strata and a subset of each sampled record's text.
- The 18/50 adult-industry count is a preliminary manual content triage, not a formal policy classification.
- No weighted corpus-wide accuracy, precision, or recall is claimed.
- No source license is cleared by this audit.
