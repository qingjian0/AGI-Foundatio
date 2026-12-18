# AGI-100M training-contract reconciliation — 2026-12-19

## Executive finding

The repository currently contains two distinct 100M model/tokenization tracks. They are both valid engineering candidates, but they do not share an interchangeable token unit or training contract. Do not merge their corpus counts, claim a single 2B-token release, or compare architecture results across the tracks until a common tokenizer and data contract are selected.

## Track A — PR #30 SentencePiece language-model baseline

The src/agi_ai/lm100m/model.py implementation defines LMConfig.vocab_size=16,384 by default and the documented reference configuration has **97,632,000 trainable parameters**.

Its token/data path is SentencePiece-based:

- scripts/train_tokenizer.py trains BPE SentencePiece models (16K, 24K, or 32K candidates).
- scripts/encode_corpus.py loads a SentencePiece model, encodes each document and appends one EOS ID, writing int32 token IDs plus document spans and a tokenizer-hash manifest.
- scripts/count_corpus_tokens.py counts SentencePiece pieces and adds one EOS per document when the tokenizer defines EOS.
- scripts/pretrain_lm100m.py instantiates AGI100MLM and consumes token-ID tensors or mapped raw-int32 shards.

Therefore the old acquisition snapshot of **1,207,648,609 SentencePiece pieces + EOS** is measured in Track A's unit. It cannot be interpreted as UTF-8 byte tokens or as the exact byte budget of Track B.

The current configs/mixture/agi-100m-v1.json also records an earlier 2B-token mix: zh-general 32%, en-general 18%, math-logic 10%, code 12%, science-tech 10%, books-encyclopedia 8%, education-tutorials 5%, other-languages 5%. Treat this as an earlier candidate configuration, not the latest byte-plan mix.

## Track B — PR #47 matched family references

The four 100M architecture references use a 256-entry byte vocabulary with UTF-8 bytes mapped directly to IDs. The selected candidates are:

| Family | Parameters |
|---|---:|
| Transformer | 100,024,704 |
| Diagonal SSM | 99,999,240 |
| RWKV-inspired | 99,999,672 |
| Linear Attention | 99,971,370 |

Its corpus-plan audit uses **2,000,000,000 UTF-8 bytes = 2,000,000,000 byte-token targets**. The audited target category allocation is Chinese 35%, English 20%, code 15%, math/logic 10%, science/technology 10%, general web 5%, books/encyclopedia 3%, other 2%.

The 2B-byte plan is not the same quantity as 2B SentencePiece tokens. The latest architecture profile reports are full-context CPU forward/backward measurements only; they do not constitute optimizer-step or formal training evidence.

## Separate 129,600-parameter Foundation lane

scripts/train_byte_lm.py imports FoundationModel and FoundationMemoryModel. It trains the 129,600-parameter Foundation candidates on raw UTF-8 bytes. This script is not the 100M AGI100MLM trainer and must not be used as proof that the 100M SentencePiece pipeline is byte-token based.

## Current governance state shared by the project

- The latest byte-level corpus-plan audit reports 18 registered sources, 14 active sources, and **0/14 approved**.
- The 600-row and 180-row audit packs still require human annotations.
- Candidate sample acquisition does not establish source approval or a frozen training release.
- The SentencePiece and byte-token acquisition snapshots have different units and different mixtures; neither is a 2B fully approved, assembled training corpus.

## Reconciliation sequence

1. Keep Track A and Track B manifests, tokenizer hashes, counts, and budget units separate.
2. Select the canonical tokenizer/model contract through measured held-out bits-per-byte, sequence length, parameter overhead, throughput, and downstream evaluation on identical source text.
3. Once selected, recount the same globally deduplicated and approved documents with that exact tokenizer; publish per-source × primary-category × language × split counts.
4. Reconcile the mixture weights to one canonical version. Do not silently treat the older 32/18/12/10/10/8/5/5 SPM candidate as the newer 35/20/15/10/10/5/3/2 byte plan.
5. Build and hash a frozen train/validation/test release, verify every source approval and record-level provenance, then run the actual 100M training entrypoint.

## Evidence boundary

No tokenizer track has been formally promoted as the final AGI-100M training contract. The profile results and the corpus-plan validation are engineering evidence only. Formal 100M pretraining runs remain **0**.
