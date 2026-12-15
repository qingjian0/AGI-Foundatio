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
