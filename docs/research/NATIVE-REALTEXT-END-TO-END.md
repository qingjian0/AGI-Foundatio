# Native real-text integration smoke

The workflow `Native real-text train and evaluate` runs the existing
`scripts/run_native_cpython_pilot.py --reversible` at pinned trainer
`094ac0c`. It initializes 97,632,000 parameters randomly and trains for
24 CPU updates, saving at update 12 and continuing from that checkpoint
for the remaining 12. No pre-trained weights are loaded.

The reusable entry point `scripts/evaluate_native_realtext.py --repo
trainer-pinned --archive PATH --training-output DIR --report REPORT` accepts
the pilot's output directory. It verifies archive, tokenizer/profile and
checkpoint digests, then strict-loads the weights-only export on CPU. It
scores fixed raw prefixes of the pinned logging HOWTO, sorting HOWTO and
decimal library reference, all outside the tutorial train/validation
paths. The original sealed tutorial test is never scored by the model;
the upstream pilot may encode it before training.

We score each real excerpt with reversible tokenizer IDs, in independent
128-piece windows initialized with the training EOS boundary. The
denominator is exact raw UTF-8 bytes; no terminal EOS is scored. We
reject normalized whole-excerpt containment and sampled 128-character
exact matches against the train/validation chapters. This is a lexical
check, not a semantic deduplication guarantee. The example greedy
completion is produced by the **new checkpoint**, not graded. The workflow
repeats the evaluator in a clean process and requires identical JSON.

Only JSON metrics, document/sample provenance, model/ tokenizer hashes
and the short decode are uploaded. No checkpoint, weights, corpus or
raw source text is published. This is a short engineering smoke on one
seed and three English technical excerpts, not formal pretraining, a
capability evaluation or a deployment decision.
