# Trainable ANC-native evidence addressing

## Hypothesis

The first ANC evidence-bank prototype can retrieve notes when address vectors are supplied or when the model's current hidden representations already cluster by the same fact. The unresolved question is whether the ANC representation itself can learn a key/query-compatible address without adding a separate trainable address head.

This experiment trains the existing 7,552-parameter ANC diagnostic model with a symmetric contrastive objective. Note and query encodings share the same ANC model weights. The note contains an entity, attribute, and randomly changing value; the query contains only the entity and attribute. Training and evaluation use disjoint entity–attribute combinations while retaining all atomic entity and attribute symbols in the training split. The follow-up comparison adds a second equal-length note/query template pair, with per-example note and query template choices randomized independently during the augmented arm.

## Training objective

For notes n_i and queries q_i, use normalized pooled causal hidden features:

    z_n = normalize(mean_t h_t(note))
    z_q = normalize(mean_t h_t(query))

    logits = z_q @ z_n.T / temperature

    L = 0.5 * (CE(logits, target) + CE(logits.T, inverse_target))

This objective teaches the shared ANC feature space to align a query with its corresponding memory note. It introduces no new trainable parameters. The inverse target is computed from the permuted query order, not assumed to be the identity permutation.

## Evaluation

For each seed, report:
- initial and final fixed-batch contrastive loss;
- retrieval on seen training combinations;
- retrieval on unseen entity–attribute combinations;
- retrieval with a held-out note/query template;
- matched single-template versus cross-template-augmentation training;
- sweep of semantic/dynamic address weights and CPU query latency;
- direct dense cosine retrieval;
- the integrated ANCEvidenceBank dual-address route;
- semantic-only addressing;
- shuffled raw-note binding;
- random note baseline;
- persistent archive tensor bytes.

The held-out combinations share atomic IDs with training but not pair combinations. The template-shift split is a stronger lexical distribution-shift diagnostic. Both remain synthetic byte tasks.

## Evidence boundary

This is a 7,552-parameter CPU training diagnostic, not the 99.8M ANC pretraining run. It does not use the 2B-byte corpus, GPU training, natural-language source text, or independently curated language benchmarks. High accuracy here would support only the narrow claim that ANC can learn a compositional query-to-note address under this synthetic protocol. Promotion still requires natural-language held-out documents, overwrite/update controls, multi-hop queries, and fair comparison against recurrent-only ANC, an oracle address, and a strong attention baseline.
