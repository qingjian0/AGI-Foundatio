# Frozen full bilinear readout on native recurrent and matrix states

Study only; no default changes. Prior rank-one query experiment failed distant recall. This independent diagnostic uses three exact private 24,530-parameter native floor checkpoints (seeds 17,29,43) and freezes all language-model weights. New heldout sources: pinned CPython descriptor guide, Julia methods, Rust generic syntax. Only the same six prior CPython training documents enter the head fit/calibration, with logging reserved for calibration and lexical anchors disjoint across fit/calibration/heldout. All source bytes and Git blob hashes verified; 32-gram overlap excluded as in inherited query generator. No formal corpus release.

The new head uses a full 64×32 bilinear map plus a shared scalar bias (2,049 trainable coefficients). Matrix state uses first four columns in each of two layers; recurrence uses 32 features per layer, same readout dimension but not equal full persistent-state capacity. Query is encoded independently from zero by the frozen model. The score uses only one prefix state and one candidate query, not the other answer's context. Zero state is the matched control. Fit uses CE for the two-option response and independent BCE on true/false examples, 600 AdamW updates per seed/arm, only lags 64 and 128. Separate logging source calibration fixes a threshold with at most 5% observed single-candidate false acceptance; heldout is not used for threshold selection. Two absent candidates from a separate pair are explicitly verified absent in both prefix/filler contexts. Strict > threshold applies, including ties. All nine runs use identical sampling per seed, and base weights were checked bitwise unchanged. No external model weights.

## Results

404 fit /120 calibration /240 heldout pairs. 5,400 actual head optimizer updates, 345,600 prefix-state exposures, 691,200 binary labels; 3,688,704 actual input bytes in the frozen model's one-time feature extraction across seeds, not 3.69M training target bytes. Head fits only, not language-model learning.

| Arm | heldout 64/128 choice | both correct | swapped | independent accept true | false accept | both absent false accept |
|---|---:|---:|---:|---:|---:|---:|
| Matrix |51.15%|7.01%|48.85%|5.42%|4.13%|8.72%|
| Recurrent |49.93%|0.56%|50.07%|5.21%|5.17%|8.23%|
| Zero |50%|0%|50%|0%|0%|0%|

Matrix fit 59.16%, calibration 49.86%, heldout 51.15%. Richer readout alone does not establish useful distant recall. Matrix at lag192 is 50.28% choice, 2.92% both. All prior substantive long-lag gates fail (65% accuracy, +10pp vs recurrent, 30% both correct, swap drop 20pp); reset 50% passes. Newly explicit absolute-reject tests fail true recall and both-absent false acceptance. No promotion of this head. Frozen LM logits/weights unaffected; no new ordinary LM BPB or autoregressive ability claim. Next meaningful intervention must change the learned write/address representation under a causal paired objective or compare a capacity-matched explicit memory mechanism rather than another frozen head on the same state.

Reproduction: `full_bilinear.py` uses `bilinear-pins.json` without changing earlier query pins; `summarize_bilinear.py` records a content-hash-only ledger. Private frozen model and fitted head checkpoints not published. CI checks synthetic forward/gradient/threshold and previous alignment tests; real-text runs performed locally.
