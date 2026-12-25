# ANC adaptive ridge gate — opt-in CPU reference

Base: 3c7d4ec52773493fc80f7ff74e69061bfcc0e988 (RidgeANC). Existing defaults unchanged. Study-only, not formal corpus training.

For normalized key k, bounded observation weight beta and learnable scalar forgetting lambda in [0.9, 0.9999], maintain FP64 sufficient statistics A, B:
- A' = lambda A + (1-lambda) alpha I + beta k k^T
- B' = lambda B + beta k u^T
- r = q^T solve(A', B').

A starts at alpha I; induction ensures A >= alpha I. For bounded values and beta <= 1, finite maximum lambda < 1 implies bounds on A and B (not a bound on all model activations). The adaptive gate reuses the StableMemory projection's decay channels; a parameter-count-, state- and layout-matched fixed gate initializes identically. Compared with StableMemory, state layout and bytes differ: KxK + KxV FP64, and a serial Cholesky solve adds cost. This is not a drop-in checkpoint migration or a fused kernel.

Predeclared tests: sufficient-statistic SPD floor and lambda=1 endpoint, conflicting write and fixed gate controls, finite nonzero decay gradient, empty/nonfinite state, chunk/full logits, carries and parameter gradients. Three seeds 17/29/53, paired fixed/adaptive 500-step CPU study with identical random starts and initialization, CPython introduction/controlflow pinned version + SHA256. Report held-out BPB, distinct target positions, elapsed update time, and gate range. No checkpoint or corpus is published. No claim of improved language or memory capability until measured.

Mathematical lineage: discounted least squares/RLS (not invented here), Gated DeltaNet https://arxiv.org/abs/2412.06464, variable-direction forgetting https://arxiv.org/abs/2003.03523. New candidate: learn the bounded forgetting gate within this native ANC alternative; proof is a limited invariant and not a generalization guarantee. Reject naive directional Abar = alpha I + D(A-alpha I)D, Bbar = DB as a replacement: scaling the same historical feature by sqrt(lambda) while leaving value unchanged biases steady predictions by up to approximately 1+sqrt(lambda); arbitrary orthogonal writes can grow B unboundedly. Candidate must compete with the existing delta memory and the fixed gate without weakening existing acceptance gates.
