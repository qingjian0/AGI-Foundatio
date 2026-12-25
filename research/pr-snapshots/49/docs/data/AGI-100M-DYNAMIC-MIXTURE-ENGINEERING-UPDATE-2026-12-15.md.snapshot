# AGI-100M dynamic mixing and document-sampling update — 2026-12-15

## Current implementation state

The research branch now contains a document-aware extension to the category mixture sampler.

- It reads the encoder token-manifest fields `document_index`, `document_index_sha256`, and `documents`.
- Each document span is checked against its shard token count, contiguous offsets, split, source ID, dataset revision, config, declared license, review status, and category.
- On first use for a context length, the JSONL document index is streamed to a compact little-endian int64 pair cache containing `(token_start, token_end_exclusive)`. The cache is memory-mapped for document selection.
- Sampling first chooses a category by the current mixture weights, then a shard, then a document, then a window contained entirely in that document.
- Documents shorter than the requested context length are excluded.
- Checkpoints preserve the base sampler RNG and counters plus the document-index hashes and document-sampling mode.
- Old manifests with no document indexes remain compatible. The training CLI has `--require-document-index` to require complete coverage for a run.

The document sampler currently samples eligible documents uniformly within a selected shard, then samples the context start uniformly inside the selected document. This intentionally avoids making long documents dominate solely because they contain more possible windows. It is a policy choice to benchmark, not a proven optimum.

## Storage and memory constraints

The existing token loader has two materially different storage paths:

- `raw-int32-le`: disk-backed memory mapping and suitable for large corpus shards.
- `torch`: loads the entire tensor into host memory.

The document-range cache is mmap-backed, but it does not change the storage behavior of the token shard itself. Corpus-scale training should therefore use raw-int32 shards and keep train/validation/test as separate manifests. The current CPU smoke fixtures use small Torch tensors only for test convenience.

## Dynamic-mixture research update

Two recent ACL papers strengthen the case for comparing periodic adaptation with proxy-trajectory prediction rather than treating one fixed mix as universally optimal.

### RegMix-D (Findings IJCNLP-AACL 2026)

RegMix-D extends proxy-based mixture selection by retaining intermediate validation-loss trajectories instead of only each proxy's endpoint loss. Its predictor conditions on training progress, the current mixture, and the current loss to estimate the next interval's loss. It supports offline schedules and online adaptation using the target model's observed state.

The paper reports experiments with a 1B target model on 25B Pile tokens and 13 downstream tasks. It reports gains over static RegMix, including a result with 128 proxy models using 25% of RegMix's proxy compute budget. These numbers are evidence for the method in that experimental setting; they are not a 100M/2B recipe and should not be copied as guaranteed gains.

Primary source: https://aclanthology.org/2026.findings-aacl.84/

### TiKMiX (ACL 2026)

TiKMiX proposes semi-dynamic mixing based on Group Influence and the empirical observation that relative domain-influence rankings can remain stable across longer intervals. Rather than continuously recomputing weights, it updates the mixture periodically.

The paper reports lower overhead than RegMix and improvements across nine downstream benchmarks. For this project, its useful implication is to benchmark low-frequency mixture updates before attempting expensive continuous adaptation. The current per-domain validation-loss controller is inspired by the same periodic-update principle; it is not a reproduction of TiKMiX's Group Influence method.

Primary source: https://aclanthology.org/2026.acl-long.261/

## Proposed 100M-scale comparison

Use one pinned tokenizer, one eligible-data manifest, fixed validation documents, identical optimizer schedules, matched training-token budgets, and a shared seed set.

Compare four policies:

1. Static target prior.
2. Existing heuristic-v1 scheduler based on quota gaps, with quality feedback only after the weighted human audit is labeled.
3. Periodic semi-dynamic updates using fixed per-category validation signals and bounded weight changes.
4. A RegMix-D-lite predictor trained on proxy validation-loss trajectories.

A practical pilot is to begin with 8–16 distinct mixture candidates and two seeds per candidate, record multiple per-domain validation points along each trajectory, and fit a deliberately small predictor. Promote only a few candidate policies to a three-seed confirmation run. The candidate count and schedule are proposed budget controls; they are not paper-derived optimal values.

At each scheduled switch, optimize a pre-registered multi-domain objective rather than one pooled loss. Normalize each category's validation loss against its own fixed baseline; penalize worst-domain deterioration and abrupt changes; enforce source eligibility, category floors, unique-data supply, and exposure caps. Report per-category losses, downstream capability scores, uncertainty across seeds, tokens sampled per category, unique-source exposure, and controller overhead.

The first acceptance gate is engineering correctness: deterministic batches, no cross-document windows, exact checkpoint-resume reproduction, train/validation split isolation, and stable weight updates. Only after that should results be interpreted as evidence about which mixture policy performs best.

## New corpus-pilot metadata finding

The 2026-12-15 bounded acquisition run produced 10,082,066 SentencePiece pieces-plus-EOS across 10,000 deduplicated documents. The inventory reported all tokens under `unspecified` because the acquisition workflow omitted the collector's `--category` parameter. The workflow has now been corrected so:

- Chinese and English Wikipedia are labeled `books-encyclopedia`.
- FineWeb-Edu English is labeled `education-tutorials`.

The batch remains a candidate pilot. All three source records are still marked `pending`; no token from this batch is considered eligible for production training until source review is completed and the data is reconciled against the global exact/near-deduplication inventory.

The original category-missing run was 49496649624 (artifact 16857579519). The corrected-category acquisition completed successfully as run 49497139467, artifact 16858640548 (43,865,093 bytes). Its token count is 10,082,066 across 10,000 deduplicated documents: 7,062,879 in `books-encyclopedia` and 3,019,187 in `education-tutorials`. The split counts are 9,658,589 train, 201,794 validation, and 221,683 test tokens. The source-language metadata labeled 5,000 Chinese and 5,000 English documents; the script also recorded 239 disagreements with its Unicode-script heuristic. The bounded pilot reported zero normalized exact-duplicate groups across its three inputs, but it has not been globally near-deduplicated against the wider corpus.

## Current acceptance status

- Document-bound sampler implementation is committed.
- Boundary, short-document exclusion, tamper-detection, exact-next-batch checkpoint tests, and a training-entrypoint integration test in forced document-index mode are present.
- The most recent completed pytest stage passed after updating the default-config expectation; full Foundation validation is still running at the current branch head.
- Full lint and all smoke tests must pass on the latest branch head before this sampler is considered stable.
- The new corpus batch is collected, but not production-eligible.


## Research update: mixture optimization and domain structure (2026-12-15)

### RegMix-D: proxy trajectories, offline or online

RegMix-D uses complete proxy loss trajectories rather than only endpoint losses. The predictor conditions on the current training step, mixture, and loss, and supports either a full offline schedule or online adaptation from the target model's observed loss. The paper reports results on a 1B target model trained for 25B Pile tokens and transfer experiments at 7B/100B tokens. These results motivate collecting intermediate checkpoints in proxy runs; they do not establish a 100M/2B-token optimum.

Project implication: retain the current deterministic offline schedule as the first operational mode. A future RegMix-D-lite experiment should learn from trajectories collected under controlled proxy mixes, then compare its held-out predictions against heuristic-v1 and periodic validation-based schedules. Do not call the existing schedule compiler an online controller.

Primary source: https://aclanthology.org/2026.findings-aacl.84/

### TiKMiX: periodic influence updates

TiKMiX argues that relative domain influence rankings can remain stable over longer intervals and uses Group Influence to update mixture weights periodically. Its paper reports lower compute overhead and average downstream gains in its evaluated setting. The practical project takeaway is to test a small number of scheduled updates before building a continuously changing controller. The existing validation-loss ratio feedback is not a reproduction of Group Influence.

Primary source: https://aclanthology.org/2026.acl-long.261/

### DoGraph: keep provenance domains separate from model-perceived domains

DoGraph frames domain reweighting as graph-constrained optimization and highlights the question of whether human-defined and model-perceived domains align. For this corpus, stable top-level categories must remain tied to source, license, split, and acquisition provenance. Model-derived semantic clusters can be added later as a secondary hierarchy within those categories; they must not replace source-level traceability or rights review.

Primary source: https://aclanthology.org/2026.acl-short.28/

### LinMix: design proxy experiments to identify domain contributions

LinMix treats data mixing as linear domain attribution and samples proxy mixtures at vertices of a capped simplex, with each domain at a cap or absent. The work is an October 2026 arXiv preprint and reports experiments at substantially larger model scales than this project. Its useful contribution here is experimental design: avoid drawing every proxy mixture from a narrow cloud around the same prior, because that makes domain effects difficult to identify.

A project-adapted pilot, not a literal LinMix reproduction:

1. Keep the eight provenance categories and their source gates fixed.
2. Run two anchors: the static target prior and heuristic-v1.
3. Add eight domain-dominance stress mixes. For each category in turn, allocate 50% of the candidate budget to that category and distribute the other 50% over the remaining categories in proportion to the static prior. This keeps every domain present while making the candidate mixes contrastive.
4. Use the same tokenizer, exact eligible corpus manifest, total training-token budget, optimizer schedule, evaluation documents, and paired seeds across candidates.
5. Use a small proxy model and a capped proxy-token budget to screen candidates. Advance only the strongest few to the 100M target-model confirmation run with at least three seeds.

This 10-mix design is a low-cost screening proposal, not a claim that 50% is an optimal cap. Before running it, verify each category has sufficient eligible unique tokens and set exposure caps consistently. Report per-category validation loss, task scores, worst-domain regression, sampled/unique-token exposure, and proxy/controller compute.

Primary source: https://arxiv.org/abs/2610.37390

### Revised decision

Maintain a two-level data taxonomy:

- Level 1: provenance-grounded category, source ID, revision, config, license state, split, and dedup lineage.
- Level 2: optional model-perceived semantic subdomain or graph edge, versioned and linked back to Level 1 records.

For dynamic mixing, compare four policies under a matched budget: static prior, heuristic-v1, periodic held-out-validation updates, and trajectory-predicted RegMix-D-lite. Use LinMix-inspired contrastive proxy mixes to estimate domain effects; treat DoGraph-style relations as a later constrained extension. The 100M target model's evaluation, not a larger-model paper's reported gain, decides which policy advances.

## Document sampler and storage gate update (2026-12-15)

- Repeat-exposure denominators now count only tokens inside documents long enough for the active context length. The denominator is saved in checkpoints with the active sequence length and recomputed from the pinned document index on resume.
- The compiled document-range cache now has a SHA-256 digest in addition to its source document-index digest, context length, schema version, and byte-size checks.
- The document sampler checkpoint schema is v2 because active sequence length and eligible unique-token counts are now pinned.
- `--require-disk-backed-tokens` requires every mixture shard manifest to declare `raw-int32-le`; standalone train/validation token inputs must also expose that storage format. This prevents accidentally loading corpus-scale `.pt` tensors into host RAM.
- The Foundation CI on commit `1e8713257e57094a09a426fa57d3973d0372d7cc` passed all test, smoke, pretraining-resume, and Ruff steps. The CLI-level disk-backed train/validation integration test is added in the next commit and must pass before this update is treated as fully verified.


## Reproducible 2B-token schedule template

The repository includes `corpus/mixture/stages-2b-token-budget.template.json` with four switch points (0, 400M, 1.0B, and 1.6B cumulative next-token training targets). It is a template for an eventual 2B-target run, not a generated production schedule. Replace it or adjust thresholds if the approved training budget changes.

Build a schedule only after the post-dedup SentencePiece snapshot and train mixture manifest are pinned:

```bash
python scripts/build_mixture_schedule.py \
  --snapshot artifacts/<verified-2b-snapshot>.json \
  --mixture-manifest artifacts/<verified-train-mixture-manifest>.json \
  --stages corpus/mixture/stages-2b-token-budget.template.json \
  --output artifacts/agi-100m-mixture-schedule.json
```

Run the document- and disk-backed training path with matching validation data:

```bash
python scripts/pretrain_lm100m.py \
  --mixture-manifest artifacts/<verified-train-mixture-manifest>.json \
  --validation-mixture-manifest artifacts/<verified-validation-mixture-manifest>.json \
  --mixture-schedule artifacts/agi-100m-mixture-schedule.json \
  --checkpoint checkpoints/agi-100m.pt \
  --require-document-index \
  --require-disk-backed-tokens \
  --verify-token-sha256
```

The exact train manifest, validation manifest, schedule SHA-256, document-index hashes, active context length, sampler RNG, and exposure counters are pinned in checkpoint state. A resume must retain the disk-backed requirement and document-sampling mode used to create that checkpoint.


## Per-category validation trajectory export

The pretraining runner accepts `--validation-metrics-output` together with a validation mixture manifest and positive `--eval-interval`. It records a deterministic step-0 baseline and each scheduled per-category held-out validation result as JSONL.

Each observation pins the training/validation mixture SHA-256, tokenizer SHA-256, model-config SHA-256, sequence length, batch size, evaluation batch count, and validation seed. The validation sampler is restored after every evaluation, so it reuses the same fixed held-out windows. Checkpoints bind the metrics context SHA; resume requires the same output mode and context. The metrics file is append-only, and duplicate step writes must be identical.

Convert the history into scheduler feedback, optionally merging the weighted human-audit feedback:

```bash
python scripts/build_validation_loss_feedback.py \
  --observations artifacts/domain-validation.jsonl \
  --audit-feedback artifacts/weighted-audit-feedback.json \
  --output artifacts/combined-mixture-feedback.json
```

The emitted `validation_loss_ratio` is current per-category held-out loss divided by that category's step-0 baseline loss. This normalizes initial category difficulty and estimates relative learning progress. A higher ratio means less relative loss reduction; heuristic-v1 increases sampling influence for categories whose ratio is higher, subject to clipping and stage strength. This is candidate feedback, not an optimality proof.


## Controlled schedule handoff between training phases

A resumed run may replace only the future portion of a previously loaded schedule by passing `--allow-mixture-schedule-transition`. The checkpoint records the applied switch-point prefix, current schedule SHA, next switch index, and transition history.

A replacement is accepted only when:

1. The training mixture manifest is unchanged; the schedule loader still binds to its SHA-256.
2. Every already-applied switch point is identical after schedule validation.
3. The first unapplied switch point is strictly after the checkpoint's `tokens_seen`.
4. The transition is explicitly enabled on the CLI.

This supports phase-boundary iteration: train a segment, export fixed per-category validation trajectories, build merged audit/validation feedback, compile a replacement schedule with the same historical prefix, then resume. It cannot rewrite prior switch points or historical sample exposure.
