# Fixed recall initialization sensitivity
[Original control and init](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51370873354) and [fresh arms](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51376532282). Order and evaluation seed 43, 3000 updates per arm. Batch RNG seeds 1043–4042 and 16057–19056. Excludes earlier overlapping data arm. Percent correct averaged across five delays per load and all 15 cells overall.

|Init|Data|Positions|Overall|4 facts|8 facts|16 facts|
|---|---|---|---|---|---|---|
|43|43|2512000|18.96|28.52|17.58|10.78|
|29|43|2512000|58.72|84.69|58.98|32.50|
|43|15057|2512000|18.78|27.11|17.73|11.48|
|29|15057|2512000|61.20|87.11|61.41|35.08|

Initialization 29 outperformed 43 across all three loads on both training streams. Only two previously selected initializations and one evaluation panel. Do not select a production seed from this. Next compare component-level initialization swaps on fresh seeds and independent paired-query panels.

## Raw observations
```json
[
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 50.30057265799999,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.296875,
      "4:8": 0.2734375,
      "4:32": 0.2890625,
      "4:128": 0.2578125,
      "4:256": 0.30859375,
      "8:0": 0.17578125,
      "8:8": 0.1875,
      "8:32": 0.1796875,
      "8:128": 0.1640625,
      "8:256": 0.171875,
      "16:0": 0.12890625,
      "16:8": 0.09375,
      "16:32": 0.109375,
      "16:128": 0.1015625,
      "16:256": 0.10546875
    },
    "arm": "control",
    "init_seed": 43,
    "data_seed": 43,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.18958333333333333,
    "delta_vs_control_pp": 0
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 49.931832439999994,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.8515625,
      "4:8": 0.89453125,
      "4:32": 0.8125,
      "4:128": 0.8515625,
      "4:256": 0.82421875,
      "8:0": 0.5625,
      "8:8": 0.59765625,
      "8:32": 0.62109375,
      "8:128": 0.609375,
      "8:256": 0.55859375,
      "16:0": 0.3984375,
      "16:8": 0.28515625,
      "16:32": 0.33984375,
      "16:128": 0.34375,
      "16:256": 0.2578125
    },
    "arm": "init",
    "init_seed": 29,
    "data_seed": 43,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.5872395833333334,
    "delta_vs_control_pp": 39.76562500000001
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 57.237542249,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.27734375,
      "4:8": 0.2578125,
      "4:32": 0.33203125,
      "4:128": 0.21875,
      "4:256": 0.26953125,
      "8:0": 0.14453125,
      "8:8": 0.171875,
      "8:32": 0.21484375,
      "8:128": 0.19140625,
      "8:256": 0.1640625,
      "16:0": 0.1328125,
      "16:8": 0.09765625,
      "16:32": 0.14453125,
      "16:128": 0.1015625,
      "16:256": 0.09765625
    },
    "arm": "data",
    "init_seed": 43,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.18776041666666668
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 56.558595049000004,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.828125,
      "4:8": 0.875,
      "4:32": 0.8828125,
      "4:128": 0.890625,
      "4:256": 0.87890625,
      "8:0": 0.60546875,
      "8:8": 0.64453125,
      "8:32": 0.6015625,
      "8:128": 0.578125,
      "8:256": 0.640625,
      "16:0": 0.37890625,
      "16:8": 0.359375,
      "16:32": 0.359375,
      "16:128": 0.3515625,
      "16:256": 0.3046875
    },
    "arm": "data_init",
    "init_seed": 29,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.6119791666666666
  }
]
```
