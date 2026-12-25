# ANC chunked backend CPU evidence

Source revision: aff4ebfe4630ba80fb52d27f10d1b395220d803e.
Runs: [50850596981](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50850596981), [50850609017](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50850609017).

63,394 parameters, CPU, one thread, batch 1, shared weights, forward and backward, median of three timed repetitions after warmup. All 24 logged configurations passed logits and gradient parity.

| Length | Run 1 serial seconds | Run 1 best seconds/block | Run 2 serial seconds | Run 2 best seconds/block |
|---|---:|---:|---:|---:|
|128|0.037446353|0.022218061 / 64|0.048448535|0.028104777 / 32|
|512|0.170897567|0.088021053 / 64|0.216110023|0.117003938 / 64|
|2048|0.851916161|0.408103333 / 64|1.010686465|0.488990955 / 64|

At length 2048 the measured speedups are 2.0875x and 2.0669x. Block 64 is a candidate for this specific CPU configuration, not a universal default. Short-sequence rankings vary. These measurements do not establish GPU speed, autoregressive generation speed, language quality, or large-model scaling. Next compare wider models and isolate recurrent versus memory costs before changing defaults.
