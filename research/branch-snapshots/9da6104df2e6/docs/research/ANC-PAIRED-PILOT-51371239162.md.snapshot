# ANC selection record

[Fixed recall](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51370873354) at 620242e3, 3,000 steps per arm, eval seed 43. Macro accuracy across 15 conditions: control 18.96%, init 29 only 58.72%, data 29 only 18.91%, order 29 only 19.64%. Initialization is the leading sensitivity for this pair. Data RNG ranges overlap in 2,986 of 3,000 seeds, not necessarily identical batches. Commit 82c283c changes future data draws and was not run here.

[Earlier language comparison](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51314966284): default had lowest BPB in all six seed/context pairs. Mean BPB at 128/256 positions: default 3.809/4.018, fixed 3.919/4.090, multiscale 3.893/4.078, split 3.905/4.064. Context lengths differ in update count and scored windows.

[Paired byte training](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51371239162) at 4016f0b, default ScalableANC, seed 43, 256 symbols, 1,000 updates, identical 128,000 CPython introduction text positions. Evaluated on 16 classes.rst windows and nine synthetic conditions (4/8/16 facts by 0/32/256 filler positions). Language only: 3.81176 BPB, 30/2304 hits. Joint loss +0.1 recall CE: 3.85603 BPB, 82/2304 hits with 178,560 additional input positions. Uniform guessing within the valid value set expects 72 hits. No convincing binding gain. Different vocabulary, objective and budget from Fixed recall above.

Keep language baseline. Before scaling, compare paired queries with distinct answers on identical maps, log per-seed learning curves, and separate data RNG ranges. Require independent documents and replicated gains before promotion.
