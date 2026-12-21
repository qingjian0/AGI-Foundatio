# ANC stage acceptance ledger

Base: eeada68421ef820a48ab0e699e4e6f4ea0975991. Historical adjoint branch: e4da7c7172d849f6ab4cacf4f4fe8a019a96cdb5.

Workflow success verified by API: 50545530800, 50545347698, 50546846317, 50826940945. Workflow success alone is not numeric acceptance.

## Mandatory gates (pending independent numeric revalidation)
- [ ] 9 adjoint cases, all input gradients; 24 tree scan cases; three seeds, 96 training steps.
- [ ] 4 and 16 keys, three seeds, 256 tables per seed: all new values, both exchange directions, unchanged keys correct; zero stale reads and mismatched hits; disabled memory hit rate <= 0.10.
- [ ] All chunk scans directly accepted; terminal logits absolute error <= 1e-9.
- [ ] Random positions, variable boundaries, cross-segment persistence, multi-hop and controls.
- [ ] Independent wall time and peak memory, excluding legacy benchmarks.
- [ ] GPU forward/backward and floating point error certification.
- [ ] Packed INT4 resident storage and block decode; 100K and 1M keys; independent semantic, multi-hop and forgetting tests.
- [ ] Auditable corpus, resumable training and matched-budget architecture comparisons.

Investigate reported 16-key full-scan direct acceptance bottleneck separately; do not relax thresholds. Record commit, run URL, seed, hardware, raw metrics and failures for every gate. Blocked is not passed. No paid compute, Codex or main merge.
