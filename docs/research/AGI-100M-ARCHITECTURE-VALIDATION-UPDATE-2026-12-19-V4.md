# AGI-100M architecture validation update — 2026-12-19 (v4)

## Evidence identity

- PR: #47
- Branch: `research/agi-10m-1000-architecture-v2`
- Verified HEAD: `e4d595052ac8a75198137e06a15b992d8117bdc6`
- Full-context profile workflow: [run 50442999907](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50442999907), completed successfully with all four family jobs successful.
- Full-context AdamW workflow: [run 50442999921](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50442999921), completed successfully with all four family jobs successful.
- Architecture/prototype workflow: [run 50442999929](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50442999929), completed successfully.
- Foundation validation: [run 50442999933](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50442999933), completed successfully.

## Current-HEAD execution status

The current HEAD has successful full-context profiles for:
- Transformer — artifact `17290899672` (memory ladder)
- Diagonal SSM — artifact `17291473627`
- RWKV-inspired — artifact `17291507384`
- Linear Attention — artifact `17291578185`

The current HEAD has successful full-context AdamW single-step jobs and artifacts for:
- Transformer — `17292440121`
- Diagonal SSM — `17292330721`
- RWKV-inspired — `17291612682`
- Linear Attention — `17291869519`

All four architecture families therefore have a successful current-HEAD engineering path through full-context forward/backward profiling and one AdamW optimizer update. The workflow status and artifact presence are verified; this report does not restate per-artifact numerical metrics because the artifact payloads were not independently parsed for this update.

## Interpretation boundary

- These are engineering execution checks, not evidence that one family learns better than another.
- A single AdamW update is not pretraining.
- No architecture winner is declared.
- The 1,000-candidate registry is not a matched cross-family factorial experiment: it contains 25 families with 40 variants each, while only four selected family-native implementations have executable validation.
- Formal candidate training runs remain 0.

## Next promotion gates

1. Parse and archive the four current-HEAD profile reports and four optimizer reports into one comparable result table.
2. Run equal-token-budget learning curves for all four families with at least three seeds, the same data split, tokenizer, context, optimizer policy, and evaluation suite.
3. Add held-out capability evaluation and checkpoint recovery tests.
4. Compare throughput on the same accelerator before selecting a family.
5. Keep corpus approval and formal pretraining as separate gates; the current validation does not approve any of the 14 corpus sources or publish a training corpus.
